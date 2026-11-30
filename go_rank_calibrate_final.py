"""Expanded rank calibration selected on validation, including the no-change control."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from go_competition_protocol import load_cache,rank_metrics,rank_decision
from go_rank_handicap import query_episode,existing_probability
from go_rank_final2026 import softmax

OUT=Path('outputs/aicup_final2026/rank_calibration')
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
    df,f,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy')
    val=query_episode(df,hd,1,20261104);test=query_episode(df,hd,2,20261105)
    vp=.25*existing_probability(f,val['query'])+.75*np.load('outputs/go_rank_handicap/summary_validation.npz')['probability']
    logits=np.load('outputs/go_rank_hd_cnn/cnn_validation_hd.npz')['probability']
    scores={};best=-1;choice=None
    for temp in [.5,.2,.35,.75,1.,2.]:
        for weight in [.5,.6,.7,.8,.9,1.,.4]:
            cp=softmax(logits/temp);m=rank_metrics(val['rank'],rank_decision((1-weight)*vp+weight*cp))
            config=dict(temperature=temp,cnn_weight=weight);scores[json.dumps(config,sort_keys=True)]=m
            if m['official_score']>best:best=m['official_score'];choice=config
    (OUT/'selection_frozen.json').write_text(json.dumps(dict(selected=choice,validation=scores),indent=2))
    base=np.load('outputs/go_rank_handicap/test_predictions.npz')['probability'];lp=np.load('outputs/go_rank_hd_cnn/cnn_test_hd.npz')['probability']
    final=(1-choice['cnn_weight'])*base+choice['cnn_weight']*softmax(lp/choice['temperature'])
    result=dict(change='2026-11-24 validation-selected expanded temperature and ensemble-weight calibration',selected=choice,validation_score=best,previous_validation=.6023232279950868,heldout_final=rank_metrics(test['rank'],rank_decision(final)),previous_heldout=.569792372745467,scope='Same previously inspected 395-player benchmark; calibration selected using validation only',public_score=None)
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    source=json.loads(Path('outputs/go_rank_hd_cnn/production_selection.json').read_text());w=choice['cnn_weight']
    source['rank']['weights']={'xgb':.125*(1-w),'set_network':.125*(1-w),'handicap_set':.75*(1-w),'cnn_rank':w};source['rank']['weights']={k:v for k,v in source['rank']['weights'].items() if v>0}
    source['rank']['cnn']['temperature']=choice['temperature'];source['rank']['heldout_test']=result['heldout_final'];source['rank']['update_20261124']=result['change']
    (OUT/'production_selection.json').write_text(json.dumps(source,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=6):main()
