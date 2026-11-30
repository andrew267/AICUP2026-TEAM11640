"""Nov 24 fine-tuning with actual 10-support / 1-5 query prototypical episodes."""
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from pytorch_metric_learning.losses import SupConLoss
from go_neural_recognition import Recognizer,embed_indices
from go_competition_protocol import load_cache,groups_for
from go_player_v2_final import design,metrics
from go_style_metric import ranking

OUT=Path('outputs/aicup_final2026/fewshot_neural')
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6);torch.manual_seed(20261124)
    rng=np.random.default_rng(20261124);df,features,maps=load_cache();e=design(df)
    groups={pid:idx for pid,idx in groups_for(df,0).items() if len(idx)>=15}
    by_rank=[[pid for pid,idx in groups.items() if df['rank'].iloc[idx[0]]==rank] for rank in ['D','C','B','A','1D','2D','3D','4D','5D','6D']]
    source=Path('outputs/go_neural_recognition_seed778');saved=torch.load(source/'best_identity.pt',map_location='cpu',weights_only=True)
    norm=np.load(source/'normalizer.npz');mean,scale=norm['mean'],norm['scale'];shutil.copy2(source/'normalizer.npz',OUT/'normalizer.npz')
    net=Recognizer(saved['feature_dim'],saved['players']).cuda();net.load_state_dict(saved['state_dict'])
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    epochs,steps=30,100;sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*steps)
    scaler=torch.amp.GradScaler('cuda');contrast=SupConLoss(temperature=.1)
    required=np.unique(np.concatenate(e['gallery']+e['val']));vf=np.asarray(features[required],np.float32);vm=np.asarray(maps[required]);loc={int(j):i for i,j in enumerate(required)}
    vg=[np.array([loc[int(i)] for i in ids]) for ids in e['gallery']];vq=[np.array([loc[int(i)] for i in ids]) for ids in e['val']]
    config=dict(seed=20261124,epochs_cap=epochs,steps_per_epoch=steps,players_per_batch=16,support_games=10,query_games=[1,2,3,5],lr=.0003,weight_decay=.01,schedule='cosine',objective='mean four query-size prototype CE + 0.25 SupCon + 0.1 rank CE',D4='uniform random 4 rotations x 2 reflections',initialization='own official-data-trained seed778 network',training_players=len(groups))
    (OUT/'config.json').write_text(json.dumps(config,indent=2));history=[];best=-1;stale=0
    for epoch in range(epochs):
        net.train();loss_sum=0;start=time.time()
        for step in range(steps):
            ranks=rng.choice(10,4,replace=False);pids=[pid for rank in ranks for pid in rng.choice(by_rank[rank],4,replace=False)]
            ids=np.concatenate([rng.choice(groups[pid],15,replace=False) for pid in pids])
            x=torch.from_numpy(((np.asarray(features[ids],np.float32)-mean)/scale).clip(-8,8)).cuda()
            m=torch.from_numpy(np.asarray(maps[ids],np.float32)).cuda();m=torch.rot90(m,int(rng.integers(4)),(-2,-1))
            if rng.random()<.5:m=m.flip(-1)
            labels=torch.arange(16,device='cuda').repeat_interleave(15)
            rank_labels=torch.tensor(np.repeat(ranks,4),device='cuda').repeat_interleave(15)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):emb,rank_logits=net(x,m)
            emb=emb.float();episodes=emb.reshape(16,15,-1);gallery=episodes[:,:10].mean(1)
            proto=0
            for n in [1,2,3,5]:
                query=episodes[:,10:10+n].mean(1);logits=-(query[:,None,:]-gallery[None,:,:]).square().sum(2)/.08
                proto+=torch.nn.functional.cross_entropy(logits,torch.arange(16,device='cuda'))/4
            loss=proto+.25*contrast(emb,labels)+.1*torch.nn.functional.cross_entropy(rank_logits.float(),rank_labels,label_smoothing=.03)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite few-shot loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5);scaler.step(opt);scaler.update();sched.step();loss_sum+=loss.item()
        net.eval();vectors,_=embed_indices(net,np.arange(len(required)),vf,vm,mean,scale,'cuda')
        gallery=np.stack([vectors[ids].mean(0) for ids in vg]);query=np.stack([vectors[ids].mean(0) for ids in vq]);sim=ranking(query,gallery,'euclidean')[1];score=metrics(sim,e['val_truth'])
        record=dict(epoch=epoch+1,loss=loss_sum/steps,validation=score,seconds=time.time()-start);history.append(record);print(record,flush=True)
        (OUT/'history.json').write_text(json.dumps(history,indent=2))
        if score['score']>best:
            best=score['score'];stale=0;torch.save(dict(state_dict=net.state_dict(),players=saved['players'],feature_dim=saved['feature_dim'],metric='euclidean'),OUT/'best_identity.pt')
            np.savez_compressed(OUT/'best_validation.npz',similarity=sim)
        else:stale+=1
        if stale>=6:break
    (OUT/'complete.json').write_text(json.dumps(dict(best_validation=best,epochs=len(history),training_seconds=sum(x['seconds'] for x in history),test_labels_used=False),indent=2))
    print('FEWSHOT COMPLETE',best,flush=True)
if __name__=='__main__':main()
