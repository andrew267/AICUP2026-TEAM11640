"""Audit known-player retrieval applicability without official test labels."""
import os
os.environ['AICUP_FEATURE_CACHE']='outputs/aicup_final2026/inference_cache'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from go_benchmark import CLASSES
from go_competition_protocol import load_cache,groups_for,episode,rank_metrics,rank_decision
from go_competition_submit import query_games,extract_jobs
from go_style_metric import means

def main():
    out=Path('outputs/aicup_final2026/retrieval_audit');out.mkdir(exist_ok=True)
    model=np.load('outputs/go_known_player_rank/model.npz')
    df,f,_=load_cache();groups=groups_for(df,0);rng=np.random.default_rng(238)
    sets=[];labels=[]
    for rank in CLASSES:
        eligible=[p for p,idx in groups.items() if len(idx)>=120 and df.iloc[idx[0]]['rank']==rank]
        for player in rng.choice(eligible,80,replace=False):
            sets.append(rng.choice(groups[player],int(rng.integers(5,21)),replace=False));labels.append(CLASSES.index(rank))
    controls={'known':(means(f,sets),np.array(labels))}
    e=episode(df,1,427);controls['unseen']=(means(f,e['query']),e['rank'])
    for split in ['public','private']:
        q=pd.read_csv(f'tests/rank_prediction_test_{split}.csv');jobs,sets=query_games(q)
        features,_=extract_jobs(jobs,8);controls[split]=(means(features,sets),None)
    report={};arrays={}
    for name,(raw,truth) in controls.items():
        query=(raw-model['mean'])/model['scale']@model['projection']
        d=cdist(query,model['gallery'],'sqeuclidean');order=d.argsort(1)[:,:3]
        distances=np.take_along_axis(d,order,1);pred=model['labels'][order[:,0]]
        arrays[name+'_distance']=distances;arrays[name+'_prediction']=pred
        report[name]={'nearest_distance_quantiles':np.quantile(distances[:,0],[0,.1,.25,.5,.75,.9,1]).tolist(),
                      'ratio_quantiles':np.quantile(distances[:,0]/distances[:,1],[0,.1,.25,.5,.75,.9,1]).tolist()}
        if truth is not None:report[name]['top1_rank_metrics']=rank_metrics(truth,pred)
        print(name,report[name],flush=True)
    np.savez_compressed(out/'distributions.npz',**arrays)
    (out/'results.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
