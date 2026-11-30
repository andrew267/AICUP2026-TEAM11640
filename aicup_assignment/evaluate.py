"""Compare inference-only changes without fitting on final evaluation labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from features import ROOT, LEVELS, Cache, rank_features, player_windows
from train import setup, membership, write_json
from infer import load_model, rank_probabilities, embedding_sum, aggregate, player_order, mahalanobis_transform


def rank_score(truth,pred):
    distance=np.abs(np.asarray(truth)-np.asarray(pred))
    return dict(score=float(np.where(distance==0,1.,np.where(distance==1,np.exp(-1),0.)).mean()),
                accuracy=float((distance==0).mean()),questions=len(truth))


def player_score(orders):
    hit=np.asarray(orders)[:,:5]==np.arange(len(orders))[:,None]
    return dict(score=float((hit*np.exp(-np.arange(5))).sum(1).mean()),
                accuracy=float(hit[:,0].mean()),top5=float(hit.any(1).mean()),questions=len(orders))


def rank_evaluate(args):
    setup()
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    cache=Cache(args.cache)
    config=json.loads((Path(args.weights).parent/'config.json').read_text())
    if config['protocol']=='disjoint':
        return rank_disjoint_evaluate(args,cache,out)
    _,valid,_=membership(cache,config['protocol'])
    rng=np.random.default_rng(226)
    groups=[np.asarray(g) for _,g in cache.df.iloc[valid].groupby('player_id').groups.items() if len(g)>=5]
    rng.shuffle(groups)
    if len(groups)<400:
        raise ValueError(f'Need 400 players with >=5 validation games; found {len(groups)}')
    groups=groups[:400]
    queries=[rng.choice(g,min(len(g),int(rng.integers(5,21))),replace=False) for g in groups]
    required=np.concatenate(queries)
    assert set(required)<=set(valid)
    model=load_model('rank',args.weights)
    arrays=[]
    probabilities=[]
    for start in range(0,len(required),64):
        idx=required[start:start+64]
        arrays=[rank_features(cache.get(int(i))[0]) for i in idx]
        probabilities.append(rank_probabilities(model,arrays))
    probs=np.concatenate(probabilities)
    truth=np.array([LEVELS.index(cache.df['rank'].iat[int(g[0])]) for g in queries])
    ends=np.r_[0,np.cumsum([len(g) for g in queries])]
    rules=['probability','log_probability','expected_score']
    predictions={rule:np.array([aggregate(probs[ends[i]:ends[i+1]],rule) for i in range(400)]) for rule in rules}
    selection={rule:rank_score(truth[:200],p[:200]) for rule,p in predictions.items()}
    winner=max(selection,key=lambda r:selection[r]['score'])
    changes=[r for r in rules if r!='probability']
    changed=max(changes,key=lambda r:selection[r]['score'])
    results=dict(task='rank',protocol='400 questions from the upstream 100k held-out game validation split; 200 select aggregation, 200 compare',
                 limitation='The upstream checkpoint was selected on the entire game validation split; this is internal validation, not an untouched test or leaderboard.',
                 selection=selection,selected_rule=winner,small_change_rule=changed,
                 comparison={r:rank_score(truth[200:],p[200:]) for r,p in predictions.items()},
                 training_unchanged=True,change='Multi-game aggregation/decision rule only',
                 public_baseline_reference=.4631,public_score=None)
    write_json(out/'rank_comparison.json',results)
    np.savez(out/'rank_validation_predictions.npz',truth=truth,**predictions)
    write_json(out/'rank_validation_questions.json',dict(queries=[q.tolist() for q in queries],
               sgf_hashes=cache.df.sgf_hash.iloc[required].tolist()))
    print(json.dumps(results,indent=2),flush=True)


def rank_disjoint_evaluate(args,cache,out):
    val,test=strict_episodes(cache,1,427),strict_episodes(cache,2,913)
    model=load_model('rank',args.weights)
    rules=['probability','log_probability','expected_score']
    def predictions(e):
        required=np.concatenate(e['query'])
        batches=[]
        for start in range(0,len(required),64):
            arrays=[rank_features(cache.get(int(i))[0]) for i in required[start:start+64]]
            batches.append(rank_probabilities(model,arrays))
        probs=np.concatenate(batches)
        ends=np.r_[0,np.cumsum([len(g) for g in e['query']])]
        truth=np.array([LEVELS.index(cache.df['rank'].iat[int(g[0])]) for g in e['query']])
        pred={r:np.array([aggregate(probs[ends[i]:ends[i+1]],r) for i in range(400)]) for r in rules}
        return truth,pred
    truth,pred=predictions(val)
    selection={r:rank_score(truth,p) for r,p in pred.items()}
    changed=max([r for r in rules if r!='probability'],key=lambda r:selection[r]['score'])
    truth,pred=predictions(test)
    comparison={r:rank_score(truth,pred[r]) for r in ['probability',changed]}
    existing=ROOT/'outputs/go_competition_models/rank_test.npz'
    if existing.exists():
        old=np.load(existing)
        np.testing.assert_array_equal(old['true_rank'],truth)
        # Reconstructed player membership and episode seed match the earlier
        # benchmark exactly, as checked in the source manifest/audit.
        comparison['existing_advanced_ensemble']=rank_score(truth,old['prediction'])
    result=dict(task='rank',protocol='player-disjoint; 400 validation and 400 untouched test players; queries 5-20 games',
                selection=selection,small_change_rule=changed,comparison=comparison,public_score=None,
                note='Existing advanced ensemble is an additional multi-change model, separate from the required single-change experiment.')
    write_json(out/'rank_disjoint_comparison.json',result)
    print(json.dumps(result,indent=2),flush=True)


def strict_episodes(cache,part,seed):
    _,val,test=membership(cache,'disjoint')
    indices=val if part==1 else test
    rng=np.random.default_rng(seed)
    groups=cache.df.iloc[indices].groupby('player_id').groups
    gallery,query,players=[],[],[]
    for pid,g in sorted(groups.items()):
        p=rng.permutation(np.asarray(g))
        n=int(rng.integers(5,21))
        if len(p)<100+n:
            raise ValueError(f'{pid}: insufficient games')
        players.append(pid)
        gallery.append(p[:100])
        query.append(p[100:100+n])
    assert len(players)==400
    assert not set(np.concatenate(gallery))&set(np.concatenate(query))
    return dict(players=players,gallery=gallery,query=query)


def embed_games(model,cache,required,out):
    path=out/'game_embeddings.npz'
    if path.exists():
        data=np.load(path)
        if np.array_equal(data['indices'],required):
            return data['sums'],data['counts']
    sums=np.empty((len(required),256),np.float64)
    counts=np.empty(len(required),np.int64)
    # Combine windows across many games to keep the GPU occupied.
    windows=[]
    owners=[]
    ptr=0
    start_time=time.time()
    @torch.no_grad()
    def flush():
        nonlocal ptr
        if not windows:
            return
        values=np.concatenate(windows)
        embeds=[]
        for start in range(0,len(values),1024):
            x=torch.from_numpy(values[start:start+1024]).float().cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                embeds.append(model(x).float().cpu().numpy())
        embeds=np.concatenate(embeds)
        ends=np.r_[0,np.cumsum([len(w) for w in windows])]
        for k,owner in enumerate(owners):
            sums[owner]=embeds[ends[k]:ends[k+1]].sum(0)
            counts[owner]=ends[k+1]-ends[k]
        ptr+=len(windows)
        windows.clear()
        owners.clear()
    for k,i in enumerate(required):
        b,f=cache.get(int(i))
        w=player_windows(b,f,cache.df.color.iat[int(i)])
        if not len(w):
            raise ValueError(f'{i}: empty windows')
        windows.append(w)
        owners.append(k)
        if len(windows)>=32:
            flush()
        if (k+1)%2000==0:
            print(f'Player eval games {k+1}/{len(required)} minutes={(time.time()-start_time)/60:.1f}',flush=True)
    flush()
    np.savez(path,indices=required,sums=sums,counts=counts)
    return sums,counts


def episode_vectors(e,required,sums,counts):
    lookup={int(i):k for k,i in enumerate(required)}
    def means(sets):
        vectors=[]
        for g in sets:
            positions=[lookup[int(i)] for i in g]
            vectors.append(sums[positions].sum(0)/counts[positions].sum())
        return np.stack(vectors)
    return means(e['query']),means(e['gallery'])


def distance_orders(q,c,rule):
    if rule in ['euclidean','cosine']:
        return np.stack([player_order(v,c,rule) for v in q])
    # A single distance-metric change: regularized global Mahalanobis distance.
    center,transform=mahalanobis_transform(c)
    qw=(q-center)@transform
    cw=(c-center)@transform
    return np.stack([player_order(v,cw,'euclidean') for v in qw])


def player_evaluate(args):
    setup()
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    config=json.loads((Path(args.weights).parent/'config.json').read_text())
    if config['protocol']!='disjoint':
        raise ValueError('Unseen-player evaluation requires a disjoint-trained checkpoint; tutorial model saw those players.')
    cache=Cache(args.cache)
    val,test=strict_episodes(cache,1,427),strict_episodes(cache,2,913)
    required=np.unique(np.concatenate(val['query']+val['gallery']+test['query']+test['gallery']))
    model=load_model('player',args.weights)
    sums,counts=embed_games(model,cache,required,out)
    rules=['euclidean','cosine','mahalanobis']
    q,c=episode_vectors(val,required,sums,counts)
    selection={r:player_score(distance_orders(q,c,r)) for r in rules}
    changed=max([r for r in rules if r!='euclidean'],key=lambda r:selection[r]['score'])
    selected=max(rules,key=lambda r:selection[r]['score'])
    q,c=episode_vectors(test,required,sums,counts)
    # Choice is frozen using validation before these test scores are evaluated.
    comparison={r:player_score(distance_orders(q,c,r)) for r in ['euclidean',changed]}
    existing=ROOT/'outputs/go_competition_models/identity_test.npz'
    if existing.exists():
        old=np.load(existing)
        np.testing.assert_array_equal(old['names'],np.array(test['players']))
        comparison['existing_advanced_ensemble']=player_score(np.argsort(-old['similarity'],axis=1))
    results=dict(task='player',protocol='400 validation + 400 test players, disjoint from training; 100 gallery games and 5-20 query games each',
                 selection=selection,small_change_rule=changed,selected_rule=selected,
                 comparison=comparison,change='Distance metric only; model and window aggregation unchanged',
                 public_baseline_reference=.2845,public_score=None)
    write_json(out/'player_comparison.json',results)
    np.savez(out/'player_test_vectors.npz',query=q,candidates=c)
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['rank','player'],required=True)
    p.add_argument('--cache',required=True)
    p.add_argument('--weights',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    (rank_evaluate if args.task=='rank' else player_evaluate)(args)
