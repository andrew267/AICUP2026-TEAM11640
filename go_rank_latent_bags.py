"""Fixed-color bag learning over frozen rank-CNN hidden states and SGF statistics."""
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
import copy
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from scipy.special import softmax
from go_benchmark import CLASSES
from go_competition_protocol import load_cache,groups_for,rank_metrics,rank_decision
from go_rank_samecolor import samecolor_episode,probability_hd,baseline,conditioned
from go_rank_handicap import pooled_handicap,probabilities,read_handicap
from go_rank_conditioned import ConditionedRank,loader
from aicup_assignment.features import rank_features,encode,decode

ROOT=Path('outputs/aicup_final2026/rank_latent_bags')
ENCODER=Path('outputs/aicup_final2026/rank_samecolor/conditioned_backbone.pt')

class LatentRank(nn.Module):
    def __init__(self,dim):
        super().__init__();self.network=nn.Sequential(nn.Linear(dim,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.5),nn.Linear(256,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,10));self.linear=nn.Linear(dim,10)
    def forward(self,x):return self.network(x)+.1*self.linear(x)

def game_latent(net,x,meta):
    b=net.base;extra=meta[:,:2,None,None].expand(-1,-1,19,19)
    z=torch.relu(b.bn_in(b.conv_in(torch.cat([x,extra],1))));z=b.layers(z);z=torch.relu(b.bn_in2(b.conv_in2(z)));z=torch.relu(b.fc(z.flatten(1)))
    h=net.condition[1](net.condition[0](torch.cat([z,meta],1)))
    return torch.cat([z,h],1)

@torch.no_grad()
def extract(df,hd,ids):
    ROOT.mkdir(exist_ok=True);source=hashlib.sha256(ENCODER.read_bytes()).hexdigest();cfg=ROOT/'encoder.json'
    if cfg.exists():assert json.loads(cfg.read_text())['sha256']==source
    else:cfg.write_text(json.dumps(dict(path=str(ENCODER),sha256=source,embedding_dimension=850,tta_d4=False),indent=2))
    path=ROOT/'game_latents.npy';maskpath=ROOT/'encoded.npy'
    if path.exists():values=np.load(path,mmap_mode='r+');mask=np.load(maskpath)
    else:values=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=(len(df),850));mask=np.zeros(len(df),bool);np.save(maskpath,mask)
    ids=np.asarray(sorted(set(map(int,ids))),np.int64);missing=ids[~mask[ids]]
    if len(missing):
        net=ConditionedRank().eval().cuda();net.load_state_dict(torch.load(ENCODER,map_location='cpu',weights_only=True));colors=df.color.eq('B').to_numpy(np.float32);labels=df['rank'].map(dict(zip(CLASSES,range(10)))).to_numpy();start=time.time();done=0
        dl=loader(missing,colors,hd,labels,128,4)
        for step,(x,m,_) in enumerate(dl):
            with torch.autocast('cuda',dtype=torch.bfloat16):z=game_latent(net,x.cuda().float(),m.cuda())
            batch=missing[done:done+len(x)];values[batch]=z.float().cpu().numpy().astype(np.float16);mask[batch]=True;done+=len(x)
            if (step+1)%100==0:print('LATENT ENCODE',done,'/',len(missing),'minutes',(time.time()-start)/60,flush=True);np.save(maskpath,mask)
        np.save(maskpath,mask);values.flush();del net;torch.cuda.empty_cache()
    assert mask[ids].all();return values

def pooled_latents(values,sets):
    x=np.empty((len(sets),1700),np.float32)
    for i,s in enumerate(sets):
        z=np.asarray(values[s],np.float32);x[i]=np.r_[z.mean(0),z.std(0,ddof=1)]
    return x

def bag_features(values,features,sets,hd):return np.concatenate([pooled_latents(values,sets),pooled_handicap(features,sets,hd,'summary')],axis=1)

def control(features,e,hd,tag,df):
    s=json.loads(Path('outputs/aicup_final2026/rank_samecolor/selection_frozen.json').read_text())['selected'];a=s['samecolor_set_weight'];b=s['conditioned_cnn_weight']
    return (1-b)*((1-a)*baseline(features,e,hd,tag)+a*probability_hd(features,e,hd,Path('outputs/aicup_final2026/rank_samecolor')))+b*conditioned(df,hd,e,tag)

@torch.no_grad()
def official_latents(jobs,encoder_path):
    digest=hashlib.sha256(Path(encoder_path).read_bytes());digest.update(json.dumps(jobs).encode());digest.update(Path('aicup_assignment/features.py').read_bytes());digest.update(inspect.getsource(game_latent).encode());cache=Path(os.environ.get('AICUP_FEATURE_CACHE',ROOT/'official_cache'))/('rank_latent_'+digest.hexdigest()[:24]+'.npz');cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.exists():return np.load(cache)['embedding']
    net=ConditionedRank().eval().cuda();net.load_state_dict(torch.load(encoder_path,map_location='cpu',weights_only=True));parts=[]
    for start in range(0,len(jobs),64):
        chunk=jobs[start:start+64];x=torch.from_numpy(np.stack([rank_features(decode(encode(s))[0]) for s,c in chunk])).cuda().float();meta=[]
        for s,c in chunk:
            color=float(c=='B');h=read_handicap(s);meta.append([color,h,h*(2*color-1)])
        with torch.autocast('cuda',dtype=torch.bfloat16):z=game_latent(net,x,torch.tensor(meta,dtype=torch.float32,device='cuda'))
        parts.append(z.float().cpu().numpy().astype(np.float16).astype(np.float32))
    values=np.concatenate(parts);np.savez_compressed(cache,embedding=values);return values

def main():
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'results.json').exists():print((ROOT/'results.json').read_text(),flush=True);return
    torch.set_num_threads(4);torch.manual_seed(20261124);torch.backends.cudnn.benchmark=True;torch.set_float32_matmul_precision('high');start=time.time()
    df,f,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');colors=df.color.to_numpy();rng=np.random.default_rng(20261124);groups=[];ys=[]
    for pid,ids in groups_for(df,0).items():
        choices=[]
        for color in ['B','W']:
            eligible=ids[(hd[ids]<=1)&(colors[ids]==color)]
            if len(eligible)>=5:choices.append(rng.choice(eligible,min(24,len(eligible)),replace=False))
        if choices:groups.append(choices);ys.append(CLASSES.index(df['rank'].iat[int(ids[0])]))
    val=samecolor_episode(df,hd,1,20261124);all_ids=np.unique(np.concatenate([s for choices in groups for s in choices]+val['query']));values=extract(df,hd,all_ids)
    sets=[];labels=[]
    for choices,y in zip(groups,ys):
        for _ in range(16):
            ids=choices[int(rng.integers(len(choices)))];n=int(rng.choice([n for n in [5,10,15,20] if n<=len(ids)]));sets.append(rng.choice(ids,n,replace=False));labels.append(y)
    x=bag_features(values,f,sets,hd);y=np.array(labels);mean=x.mean(0);scale=x.std(0).clip(.003);np.savez(ROOT/'normalizer.npz',mean=mean,scale=scale);x=((x-mean)/scale).clip(-8,8);xv=((bag_features(values,f,val['query'],hd)-mean)/scale).clip(-8,8);vp=control(f,val,hd,'validation',df)
    config=dict(seed=20261124,train_bags=len(y),encoded_training_and_validation_games=len(all_ids),max_games_per_color_per_training_player=24,embedding_dimension=850,input_dimension=x.shape[1],protocol='same-color 5/10/15/20 bags, HD<=1, player-disjoint',lr=.0003,weight_decay=.1,mixup_alpha=.4,smoothing=.05,ordinal_weight=.5,ema_decay=.99,epochs=50);(ROOT/'config.json').write_text(json.dumps(config,indent=2));print('TRAIN LATENT BAGS',config,flush=True)
    net=LatentRank(x.shape[1]).cuda();ema=copy.deepcopy(net).eval();opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.1);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50);weights=torch.tensor(len(y)/(10*np.bincount(y)),device='cuda',dtype=torch.float32)
    best=rank_metrics(val['rank'],rank_decision(vp))['official_score'];stale=0;history=[]
    for epoch in range(50):
        net.train();total=0.;count=0
        for ids in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/1024))):
            xb=torch.from_numpy(x[ids]).cuda();target=nn.functional.one_hot(torch.from_numpy(y[ids]).cuda(),10).float();perm=torch.randperm(len(ids),device='cuda');lam=float(rng.beta(.4,.4));xb=lam*xb+(1-lam)*xb[perm];target=lam*target+(1-lam)*target[perm];smooth=.95*target+.005
            z=net(xb);loss=-(smooth*z.log_softmax(1)*weights).sum(1).mean()+.5*(z.softmax(1).cumsum(1)-target.cumsum(1)).square().mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():
                for ep,np_ in zip(ema.parameters(),net.parameters()):ep.lerp_(np_,.01)
            total+=loss.item()*len(ids);count+=len(ids)
        schedule.step();raw=probabilities(ema,xv,'cuda');selected=None;best_epoch=-1
        for temp in [.5,1.]:
            new=softmax(np.log(raw.clip(1e-12))/temp,axis=1)
            for w in [.25,.5,.75,1.]:
                prob=(1-w)*vp+w*new;score=rank_metrics(val['rank'],rank_decision(prob))
                if score['official_score']>best_epoch:best_epoch=score['official_score'];selected=dict(weight=w,temperature=temp,validation=score);selected_probability=prob
        row=dict(epoch=epoch+1,train_loss=total/count,selected=selected,minutes=(time.time()-start)/60);history.append(row);(ROOT/'history.json').write_text(json.dumps(history,indent=2));print('LATENT EPOCH',row,flush=True)
        if best_epoch>best:
            best=best_epoch;stale=0;torch.save(dict(dim=x.shape[1],state_dict=ema.state_dict()),ROOT/'best_rank.pt');np.savez(ROOT/'validation.npz',probability=selected_probability);(ROOT/'selection.json').write_text(json.dumps(dict(epoch=epoch+1,**selected),indent=2))
        else:stale+=1
        if stale>=10:break
    if not (ROOT/'best_rank.pt').exists():(ROOT/'results.json').write_text(json.dumps(dict(selected=False,best_validation=best,reason='No validation improvement over conditioned same-color control'),indent=2));return
    selection=json.loads((ROOT/'selection.json').read_text());test=samecolor_episode(df,hd,2,20261125);values=extract(df,hd,np.concatenate(test['query']));xt=((bag_features(values,f,test['query'],hd)-mean)/scale).clip(-8,8);old=control(f,test,hd,'test',df);ck=torch.load(ROOT/'best_rank.pt',map_location='cpu',weights_only=True);ema.load_state_dict(ck['state_dict']);new=softmax(np.log(probabilities(ema,xt,'cuda').clip(1e-12))/selection['temperature'],axis=1);w=selection['weight'];prob=(1-w)*old+w*new
    result=dict(selected=selection,previous_heldout=rank_metrics(test['rank'],rank_decision(old)),updated_heldout=rank_metrics(test['rank'],rank_decision(prob)),minutes=(time.time()-start)/60,scope='Reused heldout players with fixed-color questions. Selection used validation only; official scores unknown.',public_score=None);(ROOT/'results.json').write_text(json.dumps(result,indent=2));np.savez(ROOT/'heldout.npz',probability=prob,labels=test['rank']);print('LATENT RESULT',json.dumps(result),flush=True)
    source=json.loads(Path('outputs/aicup_final2026/rank_samecolor/production_selection.json').read_text());source['rank']['weights']={k:v*(1-w) for k,v in source['rank']['weights'].items() if v*(1-w)>0};source['rank']['weights']['latent_set']=w;source['rank']['latent_set']=dict(model_dir=str(ROOT),encoder_path=str(ENCODER),temperature=selection['temperature']);source['rank']['latent_bag_experiment']=result;(ROOT/'production_selection.json').write_text(json.dumps(source,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
