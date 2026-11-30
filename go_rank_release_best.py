"""Freeze chosen candidate, removing historical components only on a validation tie/win."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from go_competition_protocol import rank_metrics,rank_decision

ROOT=Path('outputs/aicup_final2026/rank_best_release')
def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,list):return [clean(x) for x in v]
    if isinstance(v,str) and v.startswith('outputs\\'):return v.replace('\\','/')
    return v

def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',required=True);args=p.parse_args();ROOT.mkdir(exist_ok=True);src=Path(args.selection);source=json.loads(src.read_text());folder=src.parent;vp=np.load(folder/'validation.npz')['probability'];test=np.load(folder/'heldout.npz');tp=test['probability'];yt=test['labels'];yv=np.array(json.loads(Path('outputs/aicup_final2026/rank_samecolor/validation_episode.json').read_text())['rank'])
    previous=rank_metrics(yv,rank_decision(vp));oldkeys=['xgb','set_network','handicap_set','cnn_rank'];mass=sum(source['rank']['weights'].get(k,0) for k in oldkeys);pruning=dict(historical_mass=mass,adopted=False)
    if 0<mass<1:
        base_v=np.load('outputs/aicup_final2026/rank_samecolor/old_validation.npz')['probability'];base_t=np.load('outputs/aicup_final2026/rank_samecolor/old_test.npz')['probability'];pruned_v=(vp-mass*base_v)/(1-mass);score=rank_metrics(yv,rank_decision(pruned_v));pruning['validation']=score
        if score['official_score']>=previous['official_score']:
            pruning['adopted']=True;vp=pruned_v;tp=(tp-mass*base_t)/(1-mass);source['rank']['weights']={k:v/(1-mass) for k,v in source['rank']['weights'].items() if k not in oldkeys}
    weights=source['rank']['weights'];assert abs(sum(weights.values())-1)<1e-6
    result=dict(source_configuration=str(src),validation=rank_metrics(yv,rank_decision(vp)),local_heldout=rank_metrics(yt,rank_decision(tp)),old_samecolor_validation=.5631287763940023,old_samecolor_heldout=.5340609070713989,weights=weights,pruning=pruning,official_public=None,official_private=None,scope='Fixed-color HD<=1 questions, sizes 5/10/15/20. Same previously used disjoint validation/heldout player partitions. Official labels unavailable. Candidate selection used local validation; no claim of achieving the leaderboard leader score.')
    result['final_choice_note']='Individual configurations were frozen on validation before each local holdout check. D4/late-snapshot variants raised validation but did not improve the repeatedly inspected second local split and increased inference cost; final release retains the lean latent-bag model. Both local splits have been used for development and must not be represented as an untouched test.'
    source['rank']['release_20261124']=result;source=clean(source);(ROOT/'production_selection.json').write_text(json.dumps(source,indent=2));(ROOT/'results.json').write_text(json.dumps(clean(result),indent=2));np.savez(ROOT/'validation.npz',probability=vp,labels=yv);np.savez(ROOT/'heldout.npz',probability=tp,labels=yt)
    print('FROZEN RELEASE',json.dumps(result),flush=True)

if __name__=='__main__':main()
