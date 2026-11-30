"""Evaluate soft batch-prior correction; no forced label counts or test labels."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from go_competition_protocol import load_cache,rank_decision,rank_metrics
from go_rank_handicap import query_episode,existing_probability

def rebalance(p,strength):
    q=p.copy().clip(1e-12)
    for _ in range(100):
        q*=((.1/q.mean(0))**.25)[None,:];q/=q.sum(1,keepdims=True)
    return softmax((1-strength)*np.log(p.clip(1e-12))+strength*np.log(q),axis=1)

def main():
    out=Path('outputs/aicup_final2026/rank_prior_audit');out.mkdir(exist_ok=True)
    df,f,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');e=query_episode(df,hd,1,20261104)
    p=.5*(.25*existing_probability(f,e['query'])+.75*np.load('outputs/go_rank_handicap/summary_validation.npz')['probability'])+.5*softmax(np.load('outputs/go_rank_hd_cnn/cnn_validation_hd.npz')['probability']/.5,axis=1)
    scores={str(s):rank_metrics(e['rank'],rank_decision(rebalance(p,s))) for s in [0.,.25,.5,.75,1.]}
    strength=float(max(scores,key=lambda key:scores[key]['official_score']))
    t=np.load('outputs/go_rank_handicap/test_predictions.npz');p=.5*t['probability']+.5*softmax(np.load('outputs/go_rank_hd_cnn/cnn_test_hd.npz')['probability']/.5,axis=1)
    result=dict(validation=scores,selected_strength=strength,heldout=rank_metrics(t['true_rank'],rank_decision(rebalance(p,strength))),scope='Soft uniform prior from balanced training classes; no forced counts. Official class frequencies unknown.')
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
