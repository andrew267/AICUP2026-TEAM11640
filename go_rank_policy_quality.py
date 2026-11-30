"""Denser external human-policy profiling; pilot before expensive full extraction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
import joblib
from go_rank_predictor import parse_moves
from go_competition_protocol import load_cache,groups_for,rank_metrics,rank_decision
from go_rank_handicap import query_episode
from go_human_rank import load_records,GTP

PROFILES=['11k','1d','6d']
ROOT=Path('outputs/aicup_final2026/policy_quality')
ENGINE=Path('outputs/go_human_rank/katago/engine/katago.exe').resolve()
WEIGHT=Path('outputs/go_human_rank/katago/b18c384nbt-humanv0.bin.gz').resolve()
def get_design(df,hd,mode):
    rng=np.random.default_rng(20261124);train=[];labels=[]
    groups=groups_for(df,0)
    classes=['D','C','B','A','1D','2D','3D','4D','5D','6D']
    for label,rank in enumerate(classes):
        eligible=[]
        for pid,ids in groups.items():
            ids=ids[hd[ids]<=1]
            if len(ids)>=20 and df['rank'].iloc[ids[0]]==rank:eligible.append(ids)
        for j in rng.choice(len(eligible),20 if mode=='pilot' else 80,replace=False):
            ids=eligible[j];n=int(rng.integers(5,21));train.append(rng.choice(ids,n,replace=False));labels.append(label)
    e=query_episode(df,hd,1,20261104)
    selected=np.concatenate([np.flatnonzero(e['rank']==i)[:10] for i in range(10)]) if mode=='pilot' else np.arange(len(e['rank']))
    return train+[e['query'][i] for i in selected],np.array(labels),e['rank'][selected]

def extract(records,sets,hd,samples,out):
    out.mkdir(parents=True,exist_ok=True);path=out/'features.npz'
    signature=hashlib.sha256(json.dumps([list(map(int,x)) for x in sets]).encode()).hexdigest()
    if path.exists():
        saved=np.load(path);assert str(saved['signature'])==signature;return saved['features']
    jobs=[];targets={};expected=np.zeros((len(sets),3),int);rng=np.random.default_rng(20261124)
    # Fixed sample counts represent all supplied games, not only their first six.
    for q,indices in enumerate(sets):
        budget=max(2,int(np.ceil(samples/len(indices))))
        for g,idx in enumerate(indices):
            sgf,color=records[int(idx)];moves=parse_moves(sgf)
            turns=[i for i,(c,x,y) in enumerate(moves) if c==color and x>=0 and 20<=i<=240]
            if not turns:continue
            take=sorted(rng.choice(turns,min(budget,len(turns)),replace=False).tolist())
            gtpmoves=[[c,'pass' if x<0 else f'{GTP[x]}{19-y}'] for c,x,y in moves[:max(take)]]
            for p,profile in enumerate(PROFILES):
                key=f'{q}_{g}_{p}';targets[key]={i:(moves[i][2]*19+moves[i][1],i) for i in take}
                jobs.append(dict(id=key,moves=gtpmoves,rules='chinese',komi=.5 if hd[idx]==1 else 7.5,boardXSize=19,boardYSize=19,analyzeTurns=take,includePolicy=True,maxVisits=1,overrideSettings={'humanSLProfile':'rank_'+profile,'ignorePreRootHistory':False}))
                expected[q,p]+=len(take)
    raw=[[[] for _ in PROFILES] for _ in sets];total=int(expected.sum());config=out/'engine.cfg'
    config.write_text('logToStderr = true\nnumAnalysisThreads = 128\nnumSearchThreadsPerAnalysisThread = 1\nnnMaxBatchSize = 128\nnnCacheSizePowerOfTwo = 17\nnnMutexPoolSizePowerOfTwo = 12\nnnRandomize = false\nmaxVisits = 1\nignorePreRootHistory = false\nanalysisPVLen = 1\n')
    (out/'design.json').write_text(json.dumps(dict(questions=len(sets),requested_samples=samples,positions=total,profiles=PROFILES,signature=signature,external_weight_sha256=hashlib.sha256(WEIGHT.read_bytes()).hexdigest(),komi='7.5 for HD0; .5 for HD1'),indent=2))
    print('POLICY EXTRACTION',len(sets),'questions',total,'positions',flush=True)
    stderr=(out/'engine_stderr.log').open('w',encoding='utf-8')
    process=subprocess.Popen([str(ENGINE),'analysis','-model',str(WEIGHT),'-config',str(config.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,encoding='utf-8',bufsize=1,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    errors=[]
    def send():
        try:
            for job in jobs:process.stdin.write(json.dumps(job)+'\n')
            process.stdin.flush()
        except Exception as exc:errors.append(str(exc))
    writer=threading.Thread(target=send,daemon=True);writer.start();done=0;start=time.time()
    try:
        while done<total:
            line=process.stdout.readline()
            if not line:raise RuntimeError(f'Engine stopped {process.poll()}')
            response=json.loads(line)
            if 'error' in response:raise ValueError(response)
            if 'policy' not in response or response.get('isDuringSearch'):continue
            q,g,p=map(int,response['id'].split('_'));target,turn=targets[response['id']][response['turnNumber']]
            policy=np.array(response.get('humanPolicy',response['policy']),np.float64)
            if policy[target]<0:raise ValueError(f'Illegal target: {response["id"]}, {turn}')
            policy=policy.clip(0);prob=max(policy[target],1e-12)
            raw[q][p].append([np.log(prob),float(policy.argmax()==target),np.log1p((policy>prob).sum()),float(-(policy*np.log(policy.clip(1e-12))).sum()),turn])
            done+=1
            if done%2000==0 or done==total:
                progress=dict(done=done,total=total,seconds=time.time()-start,positions_per_second=done/max(.01,time.time()-start));(out/'progress.json').write_text(json.dumps(progress));print('POLICY',progress,flush=True)
    finally:
        process.terminate();process.wait(timeout=30);writer.join(timeout=5);stderr.close()
    if errors:raise RuntimeError(errors)
    features=[]
    for q,indices in enumerate(sets):
        columns=[]
        for p in range(3):
            x=np.asarray(raw[q][p]);assert len(x)==expected[q,p]
            columns.extend(np.concatenate([x[:,:4].mean(0),x[:,:4].std(0),np.quantile(x[:,:4],[.1,.5,.9],axis=0).ravel()]).tolist())
            for lo,hi in [(20,80),(80,160),(160,241)]:
                z=x[(x[:,4]>=lo)&(x[:,4]<hi),:3];columns.extend((z.mean(0) if len(z) else x[:,:3].mean(0)).tolist())
        # Likelihood contrasts cancel common position difficulty.
        means=[np.asarray(raw[q][p])[:,0].mean() for p in range(3)];columns.extend([means[1]-means[0],means[2]-means[0],means[2]-means[1]])
        hh=hd[indices];colors=np.array([records[int(i)][1]=='B' for i in indices]);columns.extend([hh.mean(),colors.mean(),(hh*np.where(colors,1,-1)).mean(),len(indices)/20])
        features.append(columns)
    x=np.asarray(features,np.float32);np.savez_compressed(path,features=x,signature=signature);return x

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['pilot','full'],default='pilot');p.add_argument('--samples',type=int,default=96);args=p.parse_args()
    out=ROOT/f'{args.mode}_{args.samples}';out.mkdir(parents=True,exist_ok=True)
    df,_,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');sets,y,yv=get_design(df,hd,args.mode)
    records=load_records(df,np.unique(np.concatenate(sets)));x=extract(records,sets,hd,args.samples,out);xt,xv=x[:len(y)],x[len(y):]
    scores={};best=-1;model=None
    for C in [.01,.1,1.,10.]:
        net=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=3000));net.fit(xt,y);prob=net.predict_proba(xv);score=rank_metrics(yv,rank_decision(prob));scores[str(C)]=score
        if score['official_score']>best:best=score['official_score'];model=net;bestprob=prob
    joblib.dump(model,out/'calibration.joblib');np.savez(out/'validation.npz',probability=bestprob,labels=yv)
    result=dict(mode=args.mode,samples=args.samples,training_questions=len(y),validation_questions=len(yv),validation=scores,best_validation=best,heldout_not_evaluated=True,official_not_predicted=True)
    (out/'results.json').write_text(json.dumps(result,indent=2));print('POLICY RESULT',json.dumps(result),flush=True)
if __name__=='__main__':main()
