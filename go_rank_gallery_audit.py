"""Unlabeled cross-task identity-overlap audit; no rank predictions or labels."""
import os
os.environ['AICUP_FEATURE_CACHE']='outputs/aicup_final2026/inference_cache'
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from go_competition_submit import query_games,extract_jobs
from go_style_metric import means

def main():
    root=Path('outputs/aicup_final2026/gallery_audit');root.mkdir(exist_ok=True)
    metric=np.load('outputs/go_style_metric/fisher_metric.npz');direction=np.load('outputs/aicup_final2026/player_v2/color_direction.npy');report={};arrays={}
    for split in ['public','private']:
        c=pd.read_csv(f'tests/player_identification_candidates_{split}.csv');names=sorted(c.player_id.unique());groups=[np.flatnonzero(c.player_id.eq(n)) for n in names]
        gf,_=extract_jobs(list(zip(c.sgf_content,c.color)),6);gf-=np.where(c.color.eq('B'),.5,-.5)[:,None]*direction
        gallery=(means(gf,groups)-metric['mean'])/metric['scale']@metric['projection'][:,:128]
        for task in ['player_identification','rank_prediction']:
            q=pd.read_csv(f'tests/{task}_test_{split}.csv');jobs,sets=query_games(q);qf,_=extract_jobs(jobs,6);qf-=np.array([.5 if color=='B' else -.5 for s,color in jobs])[:,None]*direction
            query=(means(qf,sets)-metric['mean'])/metric['scale']@metric['projection'][:,:128]
            d=cdist(query,gallery,'sqeuclidean');order=np.argsort(d,axis=1)[:,:2];dist=np.take_along_axis(d,order,1);ratio=dist[:,0]/dist[:,1]
            name=split+'_'+task;report[name]=dict(distance_quantiles=np.quantile(dist[:,0],[0,.1,.25,.5,.75,.9,1]).tolist(),ratio_quantiles=np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]).tolist(),distinct_nearest_candidates=len(np.unique(order[:,0])))
            arrays[name+'_distance']=dist;arrays[name+'_nearest']=np.array(names)[order[:,0]]
            print(name,report[name],flush=True)
    np.savez_compressed(root/'distributions.npz',**arrays);(root/'results.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
