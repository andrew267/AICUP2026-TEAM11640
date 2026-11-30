"""Small, separately audited external value-change pilot, never a final default."""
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
from go_rank_policy_quality import get_design,ENGINE,WEIGHT
from go_human_rank import load_records,GTP
from go_rank_predictor import parse_moves
from go_competition_protocol import load_cache,rank_metrics,rank_decision

def main():
    out=Path('outputs/aicup_final2026/value_quality_pilot');out.mkdir(exist_ok=True)
    df,_,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');sets,y,yv=get_design(df,hd,'pilot')
    records=load_records(df,np.unique(np.concatenate(sets)));jobs=[];design={};total=0;rng=np.random.default_rng(20261124)
    for q,ids in enumerate(sets):
        for g,idx in enumerate(ids):
            sgf,color=records[int(idx)];moves=parse_moves(sgf);valid=[i for i,(c,x,yy) in enumerate(moves) if c==color and x>=0 and 20<=i<=238 and i+2<=len(moves)]
            if not valid:continue
            take=sorted(rng.choice(valid,min(len(valid),max(2,int(np.ceil(48/len(ids))))),replace=False).tolist());turns=sorted(set(t for i in take for t in [i,i+1,i+2]));key=f'{q}_{g}'
            design[key]=dict(q=q,take=take,sign=1 if color=='B' else -1,values={})
            jobs.append(dict(id=key,moves=[[c,'pass' if x<0 else f'{GTP[x]}{19-yy}'] for c,x,yy in moves[:max(turns)]],rules='chinese',komi=.5 if hd[idx]==1 else 7.5,boardXSize=19,boardYSize=19,analyzeTurns=turns,maxVisits=1,overrideSettings={'humanSLProfile':'rank_6d','ignorePreRootHistory':False}));total+=len(turns)
    cfg=out/'engine.cfg';cfg.write_text('logToStderr = true\nnumAnalysisThreads = 16\nnumSearchThreadsPerAnalysisThread = 1\nnnMaxBatchSize = 16\nnnCacheSizePowerOfTwo = 17\nnnMutexPoolSizePowerOfTwo = 12\nnnRandomize = false\nmaxVisits = 1\nreportAnalysisWinratesAs = BLACK\nignorePreRootHistory = false\nanalysisPVLen = 1\n')
    print('VALUE PILOT',total,'positions',flush=True)
    err=(out/'stderr.log').open('w',encoding='utf-8');proc=subprocess.Popen([str(ENGINE),'analysis','-model',str(WEIGHT),'-config',str(cfg.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8',bufsize=1,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    def send():
        for job in jobs:proc.stdin.write(json.dumps(job)+'\n')
        proc.stdin.flush()
    writer=threading.Thread(target=send,daemon=True);writer.start();done=0;start=time.time()
    try:
        while done<total:
            line=proc.stdout.readline()
            if not line:raise RuntimeError('Value engine stopped')
            r=json.loads(line)
            if 'error' in r:raise ValueError(r)
            if 'rootInfo' not in r or r.get('isDuringSearch'):continue
            info=r['rootInfo'];design[r['id']]['values'][r['turnNumber']]=[info['scoreLead'],info['winrate']];done+=1
            if done%3000==0:print('VALUE',done,'/',total,'seconds',time.time()-start,flush=True)
    finally:proc.terminate();proc.wait(timeout=30);err.close()
    all_values=[[] for _ in sets]
    for d in design.values():
        for t in d['take']:
            a,b,c=[np.array(d['values'][i]) for i in [t,t+1,t+2]];own=d['sign']*(a-b);opponent=-d['sign']*(b-c)
            all_values[d['q']].append([own[0],max(own[0],0),opponent[0],max(opponent[0],0),own[0]-opponent[0],own[1],abs(a[0]),t])
    x=[]
    for values in all_values:
        z=np.array(values);parts=[]
        for lo,hi in [(20,241),(20,80),(80,160),(160,241)]:
            zz=z[(z[:,-1]>=lo)&(z[:,-1]<hi),:-1]
            if not len(zz):zz=z[:,:-1]
            parts.extend(np.r_[zz.mean(0),zz.std(0),np.quantile(zz,[.1,.5,.9],axis=0).ravel()])
        x.append(parts)
    x=np.array(x,np.float32);np.savez_compressed(out/'features.npz',features=x,train_labels=y,val_labels=yv)
    results={}
    for a in [.01,.1,1.,10.]:
        m=make_pipeline(StandardScaler(),LogisticRegression(C=a,max_iter=3000));m.fit(x[:len(y)],y);results['logistic_'+str(a)]=rank_metrics(yv,rank_decision(m.predict_proba(x[len(y):])))
    for a in [10.,100.,1000.,10000.]:
        m=make_pipeline(StandardScaler(),Ridge(alpha=a));m.fit(x[:len(y)],y);results['ridge_'+str(a)]=rank_metrics(yv,np.rint(m.predict(x[len(y):])).clip(0,9).astype(int))
    report=dict(results=results,positions=total,seconds=time.time()-start,scope='200 training and 100 validation questions only; 48 own moves plus subsequent opponent per question; external human model value estimates at one visit, not ground-truth move errors; no heldout or official inference')
    (out/'results.json').write_text(json.dumps(report,indent=2));print('VALUE RESULT',json.dumps(report),flush=True)

if __name__=='__main__':main()
