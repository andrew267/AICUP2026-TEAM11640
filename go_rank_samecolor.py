"""Correct rank bag sampling to official fixed-color, 5/10/15/20-game queries."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from go_benchmark import CLASSES
from go_competition_protocol import load_cache,groups_for,rank_metrics,rank_decision,save_episode
from go_rank_handicap import pooled_handicap,existing_probability,probabilities,train_one
from go_rank_set_network import SetRankNet
from go_rank_conditioned import ConditionedRank,loader,predict
from aicup_assignment.features import Cache
from official_baseline.network import GoRankResNet
from go_improve_v2 import cnn_probabilities

ROOT=Path('outputs/aicup_final2026/rank_samecolor')

def samecolor_episode(df,hd,partition,seed):
    rng=np.random.default_rng(seed);colors=df.color.to_numpy();sets=[];labels=[];names=[];excluded=[]
    for pid,idx in sorted(groups_for(df,partition).items()):
        eligible=[idx[(hd[idx]<=1)&(colors[idx]==color)] for color in ['B','W']]
        eligible=[ids for ids in eligible if len(ids)>=5]
        if not eligible:excluded.append(pid);continue
        ids=eligible[int(rng.integers(len(eligible)))];n=int(rng.choice([n for n in [5,10,15,20] if n<=len(ids)]))
        selected=rng.choice(ids,n,replace=False);assert len(set(colors[selected]))==1
        sets.append(selected);labels.append(CLASSES.index(df['rank'].iat[int(idx[0])])) ;names.append(pid)
    return dict(query=sets,rank=np.array(labels),names=names,excluded=excluded)

def probability_hd(features,e,hd,root):
    a=torch.load(root/'summary_best.pt',map_location='cpu',weights_only=True);net=SetRankNet(a['dim']);net.load_state_dict(a['state_dict']);norm=np.load(root/'summary_normalizer.npz')
    x=pooled_handicap(features,e['query'],hd,'summary');return probabilities(net,((x-norm['mean'])/norm['scale']).clip(-8,8),'cpu')

def baseline(features,e,hd,tag):
    path=ROOT/f'old_{tag}.npz'
    if path.exists():return np.load(path)['probability']
    hp=probability_hd(features,e,hd,Path('outputs/go_rank_handicap'));base=.25*existing_probability(features,e['query'])+.75*hp
    cache=Cache('outputs/aicup_assignment/full_features');net=GoRankResNet().eval().cuda();net.load_state_dict(torch.load('outputs/aicup_assignment/rank_disjoint_10epochs/best_model.pth',map_location='cpu',weights_only=True));lp=cnn_probabilities(e,cache,net,ROOT,tag)
    p=.5*base+.5*softmax(lp/.5,axis=1);np.savez(path,probability=p);return p

def conditioned(df,hd,e,tag):
    path=ROOT/f'conditioned_{tag}.npz'
    if path.exists():return np.load(path)['probability']
    ids=np.unique(np.concatenate(e['query']));sets=[np.searchsorted(ids,s) for s in e['query']];colors=df.color.eq('B').to_numpy(np.float32);labels=df['rank'].map(dict(zip(CLASSES,range(10)))).to_numpy()
    net=ConditionedRank().eval().cuda();net.load_state_dict(torch.load(ROOT/'conditioned_backbone.pt',map_location='cpu',weights_only=True));lp=predict(net,loader(ids,colors,hd,labels,128,4),sets)
    p=softmax(lp/.5,axis=1);np.savez(path,probability=p,logits=lp);return p

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=50);p.add_argument('--sets-per-player',type=int,default=16);args=p.parse_args();ROOT.mkdir(exist_ok=True);torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    df,f,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');colors=df.color.to_numpy();val=samecolor_episode(df,hd,1,20261124)
    (ROOT/'validation_episode.json').write_text(json.dumps(dict(query=[s.tolist() for s in val['query']],rank=val['rank'].tolist(),names=val['names'],excluded=val['excluded']),indent=2))
    if not (ROOT/'conditioned_backbone.pt').exists():shutil.copy2('outputs/aicup_final2026/rank_conditioned/best.pt',ROOT/'conditioned_backbone.pt')
    cfg=dict(seed=20261124,sets_per_player=args.sets_per_player,epochs=args.epochs,protocol='Fixed color within every question; sizes in 5/10/15/20; HD<=1; original player-disjoint partitions',validation_players=len(val['names']),excluded_validation=val['excluded'],conditioned_backbone_sha256=hashlib.sha256((ROOT/'conditioned_backbone.pt').read_bytes()).hexdigest());(ROOT/'config.json').write_text(json.dumps(cfg,indent=2))
    vp=baseline(f,val,hd,'validation');print('MATCHED OLD BASELINE',rank_metrics(val['rank'],rank_decision(vp)),flush=True)
    if not (ROOT/'summary_best.pt').exists():
        rng=np.random.default_rng(20261124);sets=[];labels=[]
        for pid,idx in groups_for(df,0).items():
            choices=[idx[(hd[idx]<=1)&(colors[idx]==c)] for c in ['B','W']];choices=[s for s in choices if len(s)>=5]
            if not choices:continue
            for _ in range(args.sets_per_player):
                ids=choices[int(rng.integers(len(choices)))];n=int(rng.choice([n for n in [5,10,15,20] if n<=len(ids)]));selected=rng.choice(ids,n,replace=False);assert len(set(colors[selected]))==1;sets.append(selected);labels.append(CLASSES.index(df['rank'].iat[int(idx[0])]))
        x=pooled_handicap(f,sets,hd,'summary');xv=pooled_handicap(f,val['query'],hd,'summary');print('TRAIN SAME-COLOR BAGS',x.shape,flush=True);train_one(x,np.array(labels),xv,val['rank'],ROOT,'summary',args.epochs,'cuda');del x,xv
    hp=probability_hd(f,val,hd,ROOT);cp=conditioned(df,hd,val,'validation');scores={};best=-1;selected=None
    for alpha in [0.,.25,.5,.75,1.]:
        for beta in [0.,.25,.5,.75,1.]:
            mix=(1-beta)*((1-alpha)*vp+alpha*hp)+beta*cp;score=rank_metrics(val['rank'],rank_decision(mix));scores[str((alpha,beta))]=score
            if score['official_score']>best:best=score['official_score'];selected=dict(samecolor_set_weight=alpha,conditioned_cnn_weight=beta,validation=score)
    (ROOT/'selection_frozen.json').write_text(json.dumps(dict(selected=selected,validation=scores),indent=2));print('SAME-COLOR FROZEN',selected,flush=True)
    test=samecolor_episode(df,hd,2,20261125);old=baseline(f,test,hd,'test');hp=probability_hd(f,test,hd,ROOT);cp=conditioned(df,hd,test,'test');a=selected['samecolor_set_weight'];b=selected['conditioned_cnn_weight'];prob=(1-b)*((1-a)*old+a*hp)+b*cp
    result=dict(protocol=cfg['protocol'],validation=selected['validation'],previous_heldout=rank_metrics(test['rank'],rank_decision(old)),updated_heldout=rank_metrics(test['rank'],rank_decision(prob)),heldout_players=len(test['names']),scope='Previously used heldout player partition, newly fixed-color sampled questions. Validation-only selection, official labels unavailable.',public_score=None);np.savez(ROOT/'heldout.npz',probability=prob,labels=test['rank']);(ROOT/'results.json').write_text(json.dumps(result,indent=2));print('SAME-COLOR RESULT',json.dumps(result),flush=True)
    source=json.loads(Path('outputs/go_rank_hd_cnn/production_selection.json').read_text());s=source['rank'];s['weights']={k:v*(1-a)*(1-b) for k,v in s['weights'].items() if v*(1-a)*(1-b)>0}
    if a*(1-b):s['weights']['samecolor_set']=a*(1-b);s['samecolor_set']=dict(model_dir=str(ROOT),mode='summary')
    if b:s['weights']['conditional_cnn']=b;s['conditional_cnn']=dict(weights_path=str(ROOT/'conditioned_backbone.pt'),temperature=.5,tta_d4=False)
    s['samecolor_experiment']=result;(ROOT/'production_selection.json').write_text(json.dumps(source,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
