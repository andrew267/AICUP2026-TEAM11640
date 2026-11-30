"""Baseline and single-change inference. Invalid/missing questions fail loudly."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from features import LEVELS, Cache, encode, decode, rank_features, player_windows
from network import GoRankResNet, GoPlayerResNet
from train import setup, write_json


def load_model(task, path):
    model = GoRankResNet() if task == 'rank' else GoPlayerResNet()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval().cuda()


@torch.no_grad()
def rank_probabilities(model, arrays, batch=64):
    result=[]
    for start in range(0,len(arrays),batch):
        x=torch.from_numpy(np.stack(arrays[start:start+batch])).float().cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result.append(model(x).float().softmax(1).cpu().numpy())
    return np.concatenate(result)


@torch.no_grad()
def embedding_sum(model, windows, batch=512):
    total=np.zeros(256,np.float64)
    for start in range(0,len(windows),batch):
        x=torch.from_numpy(windows[start:start+batch]).float().cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            total+=model(x).float().cpu().numpy().sum(0)
    return total,len(windows)


def aggregate(probs, rule):
    if rule == 'log_probability':
        return int(np.log(probs.clip(1e-12)).sum(0).argmax())
    average=probs.mean(0)
    if rule == 'expected_score':
        utility=average.copy()
        utility[1:]+=np.exp(-1)*average[:-1]
        utility[:-1]+=np.exp(-1)*average[1:]
        return int(utility.argmax())
    return int(average.argmax())


def player_order(query, candidates, rule):
    if rule == 'cosine':
        q=query/max(np.linalg.norm(query),1e-12)
        c=candidates/np.maximum(np.linalg.norm(candidates,axis=1,keepdims=True),1e-12)
        return np.argsort(-(c@q),kind='stable')
    return np.argsort(np.linalg.norm(candidates-query,axis=1),kind='stable')


def mahalanobis_transform(candidates):
    center=candidates.mean(0)
    covariance=np.cov(candidates.T)
    eigenvalues,eigenvectors=np.linalg.eigh(covariance)
    ridge=float(np.trace(covariance)/len(covariance))*.1
    transform=eigenvectors/np.sqrt(np.maximum(eigenvalues+ridge,1e-12))[None,:]
    return center,transform


def question_games(row):
    n=int(row.num_games)
    if n<5 or n>20:
        raise ValueError(f'{row.question_id}: invalid num_games {n}')
    records=[]
    for i in range(1,n+1):
        s,c=row.get(f'sgf_{i}'),str(row.get(f'color_{i}')).upper()
        if not isinstance(s,str) or not s.strip() or c not in ['B','W']:
            raise ValueError(f'{row.question_id}: missing/invalid game {i}')
        records.append((s,c))
    return records


def features_job(record):
    s,c=record
    b,f=decode(encode(s))
    return b,f,c


def validate_output(frame,task,test_dir):
    if len(frame)!=800 or not frame.question_id.is_unique or frame.isna().any().any():
        raise ValueError('Submission must have 800 unique, complete questions')
    for split,prefix in [('public','pub_'),('private','priv_')]:
        source=pd.read_csv(Path(test_dir)/f'{"rank_prediction" if task=="rank" else "player_identification"}_test_{split}.csv')
        subset=frame[frame.question_id.str.startswith(prefix)]
        if len(source)!=400 or len(subset)!=400 or set(source.question_id)!=set(subset.question_id):
            raise ValueError(f'{split}: question IDs/count do not match source')
        if task=='player':
            cand=pd.read_csv(Path(test_dir)/f'player_identification_candidates_{split}.csv')
            names=set(cand.player_id)
            if len(names)!=400 or not cand.groupby('player_id').size().eq(100).all():
                raise ValueError('Expected 400 candidates, 100 games per candidate')
            for values in subset.iloc[:,1:].to_numpy():
                if len(set(values))!=5 or not set(values)<=names:
                    raise ValueError('Invalid Top-5 candidate IDs')
        elif not subset.pred_rank.isin(LEVELS).all():
            raise ValueError('Invalid rank label')


def predict(args):
    setup()
    model=load_model(args.task,args.weights)
    output=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ['public','private']:
            taskname='rank_prediction' if args.task=='rank' else 'player_identification'
            test=pd.read_csv(Path(args.test_dir)/f'{taskname}_test_{split}.csv')
            if args.task=='player':
                candidates=pd.read_csv(Path(args.test_dir)/f'player_identification_candidates_{split}.csv')
                sums,counts={},{}
                jobs=list(zip(candidates.sgf_content,candidates.color))
                # Bounded jobs avoid keeping the entire candidate feature set in RAM.
                for start in range(0,len(jobs),128):
                    values=pool.map(features_job,jobs[start:start+128])
                    for pid,(b,f,c) in zip(candidates.player_id.iloc[start:start+128],values):
                        total,n=embedding_sum(model,player_windows(b,f,c))
                        if n==0:
                            raise ValueError(f'{pid}: no player windows')
                        sums[pid]=sums.get(pid,0)+total
                        counts[pid]=counts.get(pid,0)+n
                    if start%2048==0:
                        print(f'{split} candidate games {start}/{len(jobs)}',flush=True)
                names=sorted(sums)
                centroids=np.stack([sums[p]/counts[p] for p in names])
                if args.player_rule=='mahalanobis':
                    center,transform=mahalanobis_transform(centroids)
                    centroids=(centroids-center)@transform
            for i,(_,row) in enumerate(test.iterrows()):
                records=question_games(row)
                boards=list(pool.map(features_job,records))
                if args.task=='rank':
                    probs=rank_probabilities(model,[rank_features(b) for b,_,_ in boards])
                    output.append([row.question_id,LEVELS[aggregate(probs,args.rank_rule)]])
                else:
                    sums=[embedding_sum(model,player_windows(b,f,c)) for b,f,c in boards]
                    n=sum(v[1] for v in sums)
                    if not n:
                        raise ValueError(f'{row.question_id}: no windows')
                    query=sum(v[0] for v in sums)/n
                    if args.player_rule=='mahalanobis':
                        query=(query-center)@transform
                    order=player_order(query,centroids,args.player_rule)
                    output.append([row.question_id]+[names[j] for j in order[:5]])
                if (i+1)%20==0:
                    print(f'{split} questions {i+1}/{len(test)}',flush=True)
    columns=['question_id','pred_rank'] if args.task=='rank' else ['question_id']+[f'top_{i}' for i in range(1,6)]
    frame=pd.DataFrame(output,columns=columns)
    validate_output(frame,args.task,args.test_dir)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.output,index=False)
    write_json(Path(args.output).with_suffix('.checks.json'),dict(rows=len(frame),validation='passed',
               rank_rule=args.rank_rule,player_rule=args.player_rule,weights=args.weights))


def smoke(cache_path,rank_weights,player_weights,output):
    setup()
    cache=Cache(cache_path)
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(914)
    chosen=rng.choice(len(cache.df),40,replace=False)
    model=load_model('rank',rank_weights)
    predictions=[]
    for split,indices in zip(['pub','priv'],np.split(chosen[:20],2)):
        probs=rank_probabilities(model,[rank_features(cache.get(int(i))[0]) for i in indices])
        predictions.append([f'{split}_q_smoke',LEVELS[aggregate(probs,'probability')]])
    pd.DataFrame(predictions,columns=['question_id','pred_rank']).to_csv(out/'smoke_rank.csv',index=False)
    del model
    torch.cuda.empty_cache()
    model=load_model('player',player_weights)
    groups=[np.asarray(g) for g in cache.df.groupby('player_id').groups.values() if len(g)>=4][:5]
    assert len(groups)==5
    centroids=[]
    queries=[]
    for indices in groups:
        embedded=[]
        for game in indices[:4]:
            b,f=cache.get(int(game))
            windows=player_windows(b,f,cache.df.color.iat[int(game)])
            total,n=embedding_sum(model,windows)
            assert n>0
            embedded.append((total,n))
        centroids.append(sum(v[0] for v in embedded[:2])/sum(v[1] for v in embedded[:2]))
        queries.append(sum(v[0] for v in embedded[2:])/sum(v[1] for v in embedded[2:]))
    names=[f'pub_p_smoke_{i}' for i in range(5)]
    rows=[[f'pub_q_smoke_{i}']+[names[j] for j in player_order(q,np.stack(centroids),'euclidean')[:5]] for i,q in enumerate(queries)]
    pd.DataFrame(rows,columns=['question_id']+[f'top_{i}' for i in range(1,6)]).to_csv(out/'smoke_player.csv',index=False)
    write_json(out/'smoke_checks.json',dict(saved_best_model_inference='passed',rank_questions=2,
               player_questions=5,candidate_count=5,distinct_top5=True,
               official_submission=False,note='Small local fixtures; these are NOT 800-row competition submissions.'))
    print('Both saved best_model.pth files passed end-to-end inference smoke checks.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('smoke')
    s.add_argument('--cache',required=True)
    s.add_argument('--rank-weights',required=True)
    s.add_argument('--player-weights',required=True)
    s.add_argument('--output',required=True)
    s=sub.add_parser('submit')
    s.add_argument('--task',choices=['rank','player'],required=True)
    s.add_argument('--weights',required=True)
    s.add_argument('--test-dir',required=True)
    s.add_argument('--output',required=True)
    s.add_argument('--workers',type=int,default=8)
    s.add_argument('--rank-rule',choices=['probability','log_probability','expected_score'],default='probability')
    s.add_argument('--player-rule',choices=['euclidean','cosine','mahalanobis'],default='euclidean')
    args=p.parse_args()
    if args.command=='smoke':
        smoke(args.cache,args.rank_weights,args.player_weights,args.output)
    else:
        predict(args)
