"""Validation-only adaptation to 600 candidates, 10 gallery games and 1-5 mixed-color query games."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from go_competition_protocol import load_cache,groups_for
from go_competition_submit import neural_vectors
from go_improve_v2 import covariance_similarity
from go_select_recognition import standardize_similarity
from go_style_metric import ranking

OUT=Path('outputs/aicup_final2026/player_v2')

def metrics(sim, truth):
    order=np.argsort(-sim,axis=1)[:,:5];hit=order==np.asarray(truth)[:,None]
    return dict(score=float((hit*np.exp(-np.arange(5))).sum(1).mean()),top1=float(hit[:,0].mean()),top5=float(hit.any(1).mean()))

def color_direction(df, features):
    path=OUT/'color_direction.npy'
    if path.exists():return np.load(path)
    rng=np.random.default_rng(20261124);delta=[]
    for _,ids in groups_for(df,0).items():
        b=ids[df.color.iloc[ids].to_numpy()=='B'];w=ids[df.color.iloc[ids].to_numpy()=='W']
        if min(len(b),len(w))<8:continue
        b=rng.choice(b,min(16,len(b)),replace=False);w=rng.choice(w,min(16,len(w)),replace=False)
        delta.append(np.asarray(features[b],np.float32).mean(0)-np.asarray(features[w],np.float32).mean(0))
    direction=np.mean(delta,axis=0);np.save(path,direction)
    (OUT/'color_fit.json').write_text(json.dumps(dict(training_players=len(delta),max_games_per_color=16,scope='training players only')))
    return direction

def design(df):
    rng=np.random.default_rng(20261124);names=[];gallery=[];val=[];test=[];vt=[];tt=[]
    for partition in [1,2]:
        groups=groups_for(df,partition)
        selected=sorted(rng.choice(sorted(groups),300,replace=False))
        for pid in selected:
            idx=rng.permutation(groups[pid]);target=len(names);names.append(pid);gallery.append(idx[:10])
            for n in [1,2,3,5]:
                (val if partition==1 else test).append(idx[10:10+n]);(vt if partition==1 else tt).append(target)
    assert not set(np.concatenate(gallery)) & set(np.concatenate(val+test))
    return dict(names=names,gallery=gallery,val=val,test=test,val_truth=vt,test_truth=tt)

def neural_sim(e, vectors, subset):
    gallery=np.stack([vectors[g].mean(0) for g in e['gallery']]);query=np.stack([vectors[q].mean(0) for q in e[subset]])
    return standardize_similarity(ranking(query,gallery,'euclidean')[1])

def projected(e,df,features,fitted,dim,direction,subset):
    required=np.unique(np.concatenate(e['gallery']+e[subset]));x=np.asarray(features[required],np.float32)
    if direction is not None:x-=np.where(df.color.iloc[required].to_numpy()=='B',.5,-.5)[:,None]*direction
    x=((x-fitted['mean'])/fitted['scale'])@fitted['projection'][:,:dim]
    loc={int(j):i for i,j in enumerate(required)}
    g=np.stack([x[[loc[int(i)] for i in ids]] for ids in e['gallery']]);q=np.stack([x[[loc[int(i)] for i in ids]].mean(0) for ids in e[subset]])
    return g,q

def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
    df,features,maps=load_cache();e=design(df);direction=color_direction(df,features)
    fitted=np.load('outputs/go_style_metric/fisher_metric.npz')
    ids=np.unique(np.concatenate(e['gallery']+e['val']+e['test']))
    vectors=[]
    for label,folder in [('old','outputs/go_neural_recognition'),('new','outputs/go_neural_recognition_seed778')]:
        path=OUT/f'{label}_embeddings.npz'
        if path.exists():emb=np.load(path)['embedding']
        else:
            emb,_,_=neural_vectors(np.asarray(features[ids],np.float32),np.asarray(maps[ids]),'identity',folder);np.savez_compressed(path,ids=ids,embedding=emb)
        lookup=np.zeros((len(df),emb.shape[1]),np.float32);lookup[ids]=emb;vectors.append(lookup)
    nv=[neural_sim(e,v,'val') for v in vectors]
    results={};best=-1;selected=None
    for dim in [32,64]:
        for centered in [False,True]:
            g,q=projected(e,df,features,fitted,dim,direction if centered else None,'val')
            for shrink in [.75,1.]:
                cov=standardize_similarity(covariance_similarity(g,q,np.array([len(x) for x in e['val']]),shrink,'full'))
                for weight in [0.,.2,.4,.6]:
                    for fraction in ([.5] if weight==0 else [0.,.5,1.]):
                        config=dict(dimension=dim,color_center=centered,shrinkage=shrink,neural_weight=weight,new_fraction=fraction)
                        sim=(1-weight)*cov+weight*((1-fraction)*nv[0]+fraction*nv[1]);m=metrics(sim,e['val_truth'])
                        results[json.dumps(config,sort_keys=True)]=m
                        if m['score']>best:best=m['score'];selected=config;print('NEW VALIDATION BEST',config,m,flush=True)
    frozen=dict(protocol='600 shared unseen-player gallery identities; 300 validation query identities and 300 held-out query identities; 10 gallery games each; nested query sizes 1,2,3,5; mixed B/W; all train players excluded',selected=selected,validation=results)
    (OUT/'selection_frozen.json').write_text(json.dumps(frozen,indent=2))
    # No held-out query scores have been computed before this point.
    nt=[neural_sim(e,v,'test') for v in vectors]
    def evaluate_config(c,subset,nn):
        g,q=projected(e,df,features,fitted,c['dimension'],direction if c['color_center'] else None,subset)
        cov=standardize_similarity(covariance_similarity(g,q,np.array([len(x) for x in e[subset]]),c['shrinkage'],'full'))
        w,f=c['neural_weight'],c['new_fraction'];return metrics((1-w)*cov+w*((1-f)*nn[0]+f*nn[1]),e[subset+'_truth'])
    baseline=dict(dimension=64,color_center=False,shrinkage=.75,neural_weight=.4,new_fraction=.5)
    final=dict(protocol=frozen['protocol'],selected=selected,validation_score=best,heldout=evaluate_config(selected,'test',nt),baseline_validation=evaluate_config(baseline,'val',nv),baseline_heldout=evaluate_config(baseline,'test',nt),public_score=None)
    (OUT/'results.json').write_text(json.dumps(final,indent=2));print('FINAL',json.dumps(final),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=6):main()
