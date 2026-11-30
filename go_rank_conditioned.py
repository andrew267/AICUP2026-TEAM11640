"""Color/handicap-conditioned CNN fine-tuning, with player-disjoint selection."""
import argparse
import json
import sys
import time
from pathlib import Path
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from scipy.special import softmax
sys.path.insert(0,str(Path('aicup_assignment').resolve()))
sys.path.insert(0,str(Path('official_baseline').resolve()))
from network import GoRankResNet
from features import Cache,rank_features
from train import setup
from go_competition_protocol import load_cache,rank_metrics,rank_decision
from go_rank_handicap import query_episode,existing_probability

ROOT=Path('outputs/aicup_final2026/rank_conditioned')

class ConditionedRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=GoRankResNet(in_channels=502)
        self.condition=nn.Sequential(nn.Linear(725,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,10))
        nn.init.zeros_(self.condition[-1].weight);nn.init.zeros_(self.condition[-1].bias)

    def forward(self,x,meta):
        extra=meta[:,:2,None,None].expand(-1,-1,19,19)
        b=self.base
        z=torch.relu(b.bn_in(b.conv_in(torch.cat([x,extra],1))))
        z=b.layers(z);z=torch.relu(b.bn_in2(b.conv_in2(z)))
        z=torch.relu(b.fc(z.flatten(1)))
        return b.fc_2(b.dropout(z))+self.condition(torch.cat([z,meta],1))

class Games(Dataset):
    def __init__(self,ids,colors,hd,labels):
        self.ids=np.asarray(ids);self.colors=colors;self.hd=hd;self.labels=labels
        self.cache=None
    def __len__(self):return len(self.ids)
    def __getitem__(self,item):
        if self.cache is None:self.cache=Cache('outputs/aicup_assignment/full_features')
        i=int(self.ids[item]);boards,_=self.cache.get(i)
        c=float(self.colors[i]);h=float(self.hd[i])
        return rank_features(boards),np.array([c,h,h*(2*c-1)],np.float32),int(self.labels[i])

def loader(ids,colors,hd,labels,batch,workers,shuffle=False):
    return DataLoader(Games(ids,colors,hd,labels),batch_size=batch,shuffle=shuffle,
                      num_workers=workers,pin_memory=True,persistent_workers=False)

def game_log_probability(model,x,meta,tta_d4=False):
    if not tta_d4:return model(x,meta).float().log_softmax(1)
    probabilities=[]
    for k in range(4):
        z=torch.rot90(x,k,(-2,-1))
        for flip in [False,True]:
            probabilities.append(model(z.flip(-1) if flip else z,meta).float().softmax(1))
    return torch.stack(probabilities).mean(0).clamp_min(1e-12).log()

@torch.no_grad()
def predict(model,dl,sets,tta_d4=False):
    model.eval();values=[]
    for x,m,_ in dl:
        with torch.autocast('cuda',dtype=torch.bfloat16):z=game_log_probability(model,x.cuda().float(),m.cuda(),tta_d4)
        values.append(z.cpu().numpy())
    logs=np.concatenate(values);return np.stack([logs[s].mean(0) for s in sets])

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=12);p.add_argument('--games-per-rank',type=int,default=8000);p.add_argument('--workers',type=int,default=6);p.add_argument('--batch',type=int,default=128);args=p.parse_args()
    ROOT.mkdir(exist_ok=True);setup(20261124)
    df,f,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');colors=df.color.eq('B').to_numpy(np.float32)
    classes=['D','C','B','A','1D','2D','3D','4D','5D','6D'];labels=df['rank'].map(dict(zip(classes,range(10)))).to_numpy()
    cache=Cache('outputs/aicup_assignment/full_features');assert (cache.df.sgf_hash.to_numpy()==df.sgf_hash.to_numpy()).all();del cache
    pool=[np.flatnonzero((df.partition.to_numpy()==0)&(hd<=1)&(labels==i)) for i in range(10)]
    val=query_episode(df,hd,1,20261104);v_ids=np.unique(np.concatenate(val['query']));vsets=[np.searchsorted(v_ids,s) for s in val['query']]
    vloader=loader(v_ids,colors,hd,labels,args.batch,args.workers)
    bp=.25*existing_probability(f,val['query'])+.75*np.load('outputs/go_rank_handicap/summary_validation.npz')['probability']
    public_best_base=.5*bp+.5*softmax(np.load('outputs/go_rank_hd_cnn/cnn_validation_hd.npz')['probability']/.5,axis=1)
    baseline=rank_metrics(val['rank'],rank_decision(public_best_base));print('REFERENCE',baseline,flush=True)
    model=ConditionedRank().cuda();state=torch.load('outputs/aicup_assignment/rank_disjoint_10epochs/best_model.pth',weights_only=True)
    w=state['conv_in.weight'];state['conv_in.weight']=torch.cat([w,torch.zeros_like(w[:,:2])],1);model.base.load_state_dict(state)
    for m in model.modules():
        if isinstance(m,nn.BatchNorm2d):m.momentum=.01
    ema=copy.deepcopy(model).eval();opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00001)
    config=dict(**vars(args),initial_weights='outputs/aicup_assignment/rank_disjoint_10epochs/best_model.pth',lr=.0001,weight_decay=.01,smoothing=.03,ordinal_weight=.3,ema_decay=.995,seed=20261124,train_hd_max=1,split='player-disjoint; validation 1; heldout 2 untouched until selection',d4=True,reference=baseline)
    (ROOT/'config.json').write_text(json.dumps(config,indent=2))
    rng=np.random.default_rng(20261124);history=[];best=baseline['official_score'];stale=0;started=time.time()
    for epoch in range(args.epochs):
        ids=np.concatenate([rng.choice(s,min(len(s),args.games_per_rank),replace=False) for s in pool]);rng.shuffle(ids)
        dl=loader(ids,colors,hd,labels,args.batch,args.workers);model.train();total=0.;correct=0;n=0
        for step,(x,m,y) in enumerate(dl):
            x=x.cuda().float();m=m.cuda();y=y.cuda();k=int(rng.integers(4));flip=bool(rng.integers(2));x=torch.rot90(x,k,(-2,-1))
            if flip:x=x.flip(-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=model(x,m);ce=nn.functional.cross_entropy(z,y,label_smoothing=.03)
                target=nn.functional.one_hot(y,10).float();ordinal=(z.float().softmax(1).cumsum(1)-target.cumsum(1)).square().mean();loss=ce+.3*ordinal
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            with torch.no_grad():
                for ep,mp in zip(ema.parameters(),model.parameters()):ep.lerp_(mp,.005)
                for eb,mb in zip(ema.buffers(),model.buffers()):eb.copy_(mb)
            total+=loss.item()*len(y);correct+=(z.argmax(1)==y).sum().item();n+=len(y)
            if (step+1)%100==0:print('TRAIN',epoch+1,step+1,'/',len(dl),'loss',total/n,'minutes',(time.time()-started)/60,flush=True)
        sched.step();logs=predict(ema,vloader,vsets);selected=None;score_best=-1
        for temp in [.35,.5,1.]:
            prob=softmax(logs/temp,axis=1)
            for weight in [.25,.5,.75,1.]:
                mixture=(1-weight)*public_best_base+weight*prob;score=rank_metrics(val['rank'],rank_decision(mixture))
                if score['official_score']>score_best:score_best=score['official_score'];selected=dict(temperature=temp,weight=weight,validation=score);bestprob=mixture
        record=dict(epoch=epoch+1,train_loss=total/n,train_accuracy=correct/n,selected=selected,elapsed_minutes=(time.time()-started)/60)
        history.append(record);(ROOT/'history.json').write_text(json.dumps(history,indent=2));print('EPOCH',json.dumps(record),flush=True)
        torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),epoch=epoch+1),ROOT/'last.pt')
        if score_best>best:
            best=score_best;stale=0;torch.save(ema.state_dict(),ROOT/'best.pt');np.savez(ROOT/'validation.npz',probability=bestprob,logits=logs,labels=val['rank']);(ROOT/'selection.json').write_text(json.dumps(dict(epoch=epoch+1,**selected),indent=2))
        else:stale+=1
        if stale>=4:break
    (ROOT/'complete.json').write_text(json.dumps(dict(best_validation=best,reference=baseline,epochs=len(history),minutes=(time.time()-started)/60,new_model_selected=(ROOT/'best.pt').exists()),indent=2))
    print('COMPLETE',best,flush=True)

if __name__=='__main__':main()
