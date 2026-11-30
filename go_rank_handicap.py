"""Rank experiments using the organizer's v1.1 HD metadata.

Board features remain valid: all million move sequences/labels were audited
against v1.0. HD is metadata, not an instruction to invent setup stones.
Splits remain player-disjoint. Queries are restricted to HD<=1, matching the
observed official test inputs, without using any official question labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from go_benchmark import CLASSES
from go_competition_protocol import load_cache,groups_for,pooled_features,rank_metrics,rank_decision
from go_rank_set_network import SetRankNet

HD_RE=re.compile(r'HD\[(\d+)\]')


def read_handicap(s):
    match=HD_RE.search(s)
    if match is None:
        raise ValueError('HD metadata missing; v1.1 training and official test files are required')
    n=int(match.group(1))
    if not 0<=n<=9:
        raise ValueError('Unexpected HD value')
    return n


def pooled_handicap(features,sets,handicap,mode='conditional'):
    """IDs and target ranks are never features. Color comes from existing plane."""
    width=features.shape[1]
    extra=width*2 if mode=='conditional' else 0
    result=np.empty((len(sets),width*2+extra+12),np.float32)
    for row,indices in enumerate(sets):
        f=np.asarray(features[indices],np.float32)
        hd=np.asarray(handicap[indices],np.float32)
        mean=f.mean(0)
        std=f.std(0,ddof=1) if len(f)>1 else np.zeros(width,np.float32)
        parts=[mean,std]
        if mode=='conditional':
            parts += [f[hd==value].mean(0) if (hd==value).any() else mean for value in [0,1]]
        signed=hd*np.where(f[:,1373]>.5,1.,-1.)
        scalar=np.array([hd.mean(),hd.std(),hd.max(),(hd==0).mean(),(hd==1).mean(),(hd>=2).mean(),
                         signed.mean(),signed.std(),signed.min(),signed.max(),len(f)/20,
                         (hd*f[:,1373]).mean()],np.float32)
        result[row]=np.concatenate(parts+[scalar])
    return result


def metadata(df,out,data_dir):
    path=out/'handicap.npy'
    if path.exists():
        a=np.load(path)
        assert len(a)==len(df)
        return a
    result=[];fingerprints={}
    offset=0
    for rank in CLASSES:
        source=Path(data_dir)/f'train_{rank}.csv'
        d=pd.read_csv(source)
        old=df.iloc[offset:offset+len(d)]
        for column in ['game_id','player_id','rank','color']:
            np.testing.assert_array_equal(old[column].to_numpy(),d[column].to_numpy())
        normalized=d.sgf_content.str.replace(r'HD\[\d+\]','',regex=True)
        hashes=normalized.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
        np.testing.assert_array_equal(hashes.to_numpy(),old.sgf_hash.to_numpy())
        hd=d.sgf_content.map(read_handicap).to_numpy(np.uint8)
        result.append(hd)
        fingerprints[rank]=dict(rows=len(d),HD_counts={str(k):int(v) for k,v in pd.Series(hd).value_counts().items()})
        offset+=len(d)
    a=np.concatenate(result)
    np.save(path,a)
    (out/'data_audit.json').write_text(json.dumps(dict(version='v1.1',all_1M_normalized_SGF_hashes_match=True,
                           meaning='HD metadata added; existing board/tactical cache is reusable',ranks=fingerprints),indent=2))
    return a


def query_episode(df,hd,partition,seed):
    rng=np.random.default_rng(seed)
    sets=[];labels=[];names=[];excluded=[]
    for pid,idx in sorted(groups_for(df,partition).items()):
        eligible=idx[hd[idx]<=1]
        if len(eligible)<5:
            excluded.append(dict(player_id=pid,eligible_games=len(eligible)))
            continue
        n=int(rng.integers(5,21))
        sets.append(rng.choice(eligible,min(n,len(eligible)),replace=False))
        labels.append(CLASSES.index(df['rank'].iat[int(idx[0])]))
        names.append(pid)
    if len(sets)<200:
        raise ValueError('Too few held-out players for a useful HD<=1 evaluation')
    return dict(query=sets,rank=np.asarray(labels),names=names,excluded=excluded)


@torch.no_grad()
def probabilities(model,x,device):
    model.eval()
    output=[]
    for start in range(0,len(x),1024):
        output.append(model(torch.from_numpy(x[start:start+1024]).to(device)).softmax(1).cpu().numpy())
    return np.concatenate(output)


def train_one(x,y,xv,labels,out,mode,epochs,device):
    torch.manual_seed(20261104)
    mean=x.mean(0);scale=x.std(0).clip(.003)
    np.savez(out/f'{mode}_normalizer.npz',mean=mean,scale=scale)
    x=((x-mean)/scale).clip(-8,8)
    xv=((xv-mean)/scale).clip(-8,8)
    model=SetRankNet(x.shape[1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.05)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    generator=np.random.default_rng(20261104)
    weights=len(y)/(10*np.bincount(y))
    weight_tensor=torch.tensor(weights,dtype=torch.float32,device=device)
    best=-1;stale=0;history=[]
    start=time.time()
    for epoch in range(epochs):
        model.train();total=0.;count=0
        for idx in np.array_split(generator.permutation(len(y)),max(1,int(np.ceil(len(y)/1024)))):
            xb=torch.from_numpy(x[idx]).to(device)
            target=torch.from_numpy(y[idx]).to(device)
            logits=model(xb)
            ce=torch.nn.functional.cross_entropy(logits,target,weight=weight_tensor,label_smoothing=.02)
            onehot=torch.nn.functional.one_hot(target,10).float()
            ordinal=(logits.softmax(1).cumsum(1)-onehot.cumsum(1)).square().mean()
            loss=ce+.5*ordinal
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            total+=loss.item()*len(idx);count+=len(idx)
        schedule.step()
        vp=probabilities(model,xv,device)
        score=rank_metrics(labels,rank_decision(vp))
        record=dict(epoch=epoch+1,train_loss=total/count,validation=score,minutes=(time.time()-start)/60)
        history.append(record)
        print(mode,record,flush=True)
        (out/'progress.json').write_text(json.dumps(dict(status='training',mode=mode,**record),indent=2))
        if score['official_score']>best:
            best=score['official_score'];stale=0
            torch.save(dict(dim=x.shape[1],state_dict=model.state_dict(),mode=mode),out/f'{mode}_best.pt')
            np.savez(out/f'{mode}_validation.npz',probability=vp)
        else:
            stale+=1
        (out/f'{mode}_history.json').write_text(json.dumps(history,indent=2))
        if stale>=10:
            break
    return best


def existing_probability(features,sets):
    from xgboost import XGBClassifier
    x=pooled_features(features,sets)
    xgb=XGBClassifier();xgb.load_model('outputs/go_rank_competition/best_rank_xgb.json');xgb.set_params(device='cpu')
    xp=xgb.predict_proba(x)
    ckpt=torch.load('outputs/go_rank_set_network/best_rank.pt',map_location='cpu',weights_only=True)
    net=SetRankNet(ckpt['dim']);net.load_state_dict(ckpt['state_dict'])
    norm=np.load('outputs/go_rank_set_network/normalizer.npz')
    sp=probabilities(net,((x-norm['mean'])/norm['scale']).clip(-8,8),'cpu')
    return .5*xp+.5*sp


def main(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6);torch.set_float32_matmul_precision('high')
    df,features,_=load_cache()
    hd=metadata(df,out,args.data)
    val=query_episode(df,hd,1,20261104)
    test=query_episode(df,hd,2,20261105)
    rng=np.random.default_rng(91)
    sets=[];labels=[]
    for pid,idx in groups_for(df,0).items():
        idx=idx[hd[idx]<=1]
        if len(idx)<5:continue
        label=CLASSES.index(df['rank'].iat[int(idx[0])])
        for _ in range(args.sets_per_player):
            n=min(len(idx),int(rng.integers(5,21)))
            sets.append(rng.choice(idx,n,replace=False));labels.append(label)
    y=np.array(labels,np.int64)
    print('HD-aware training bags',len(y),'training HD<=1 games',int(((hd<=1)&df.partition.eq(0)).sum()),flush=True)
    baseline=existing_probability(features,val['query'])
    baseline_score=rank_metrics(val['rank'],rank_decision(baseline))
    report=dict(protocol='player-disjoint; eligible subset of original 400 validation / 400 test players; 5-20 game questions; HD<=1 matches observed official inputs',
                feature_version='v1.1 HD metadata plus unchanged v1.0 tactical features',validation_baseline=baseline_score,training_bags=len(y),validation={})
    report.update(validation_players=len(val['names']),test_players=len(test['names']),
                  excluded_validation=val['excluded'],excluded_test=test['excluded'],
                  validation_rank_counts=np.bincount(val['rank'],minlength=10).tolist(),
                  test_rank_counts=np.bincount(test['rank'],minlength=10).tolist())
    best=baseline_score['official_score'];selected=dict(kind='previous',weight=0.,decision='expected_score')
    for mode in ['summary','conditional']:
        if not (out/f'{mode}_validation.npz').exists():
            x=pooled_handicap(features,sets,hd,mode)
            xv=pooled_handicap(features,val['query'],hd,mode)
            train_one(x,y,xv,val['rank'],out,mode,args.epochs,'cuda')
            del x,xv
            torch.cuda.empty_cache()
        vp=np.load(out/f'{mode}_validation.npz')['probability']
        for weight in [.25,.5,.75,1.]:
            p=weight*vp+(1-weight)*baseline
            for decision in ['argmax','expected_score']:
                pred=p.argmax(1) if decision=='argmax' else rank_decision(p)
                score=rank_metrics(val['rank'],pred)
                cfg=dict(kind='handicap_set',mode=mode,weight=weight,decision=decision)
                report['validation'][json.dumps(cfg,sort_keys=True)]=score
                if score['official_score']>best:
                    best=score['official_score'];selected=cfg
    report['selected']=selected
    (out/'selection_frozen.json').write_text(json.dumps(report,indent=2))
    bp=existing_probability(features,test['query'])
    report['heldout_baseline']=rank_metrics(test['rank'],rank_decision(bp))
    if selected['kind']=='handicap_set':
        mode=selected['mode'];normalizer=np.load(out/f'{mode}_normalizer.npz')
        xt=pooled_handicap(features,test['query'],hd,mode)
        ckpt=torch.load(out/f'{mode}_best.pt',map_location='cpu',weights_only=True)
        net=SetRankNet(ckpt['dim']);net.load_state_dict(ckpt['state_dict'])
        tp=probabilities(net,((xt-normalizer['mean'])/normalizer['scale']).clip(-8,8),'cpu')
        p=selected['weight']*tp+(1-selected['weight'])*bp
    else:p=bp
    prediction=p.argmax(1) if selected['decision']=='argmax' else rank_decision(p)
    report['heldout_test']=rank_metrics(test['rank'],prediction)
    report['delta']=report['heldout_test']['official_score']-report['heldout_baseline']['official_score']
    report['public_score']=None
    np.savez(out/'test_predictions.npz',probability=p,prediction=prediction,true_rank=test['rank'])
    (out/'results.json').write_text(json.dumps(report,indent=2))
    source=Path('outputs/go_improve_v3/selection.json')
    if not source.exists():source=Path('outputs/go_competition_models/selection.json')
    selection=json.loads(source.read_text())
    w=selected['weight']
    selection['rank'].update(weights={k:v for k,v in dict(xgb=.5*(1-w),set_network=.5*(1-w),handicap_set=w).items() if v>0},
            decision_rule=selected['decision'],heldout_test=report['heldout_test'],validation_selected=rank_metrics(val['rank'],rank_decision(baseline)))
    selection['rank']['evaluation']=dict(protocol=report['protocol'],validation_players=len(val['names']),
            heldout_players=len(test['names']),same_question_previous_score=report['heldout_baseline']['official_score'])
    if selected['kind']=='handicap_set':
        selection['rank']['handicap']=dict(model_dir=out.as_posix(),mode=selected['mode'],feature_version='v1.1 HD metadata')
        selection['rank']['validation_selected']=max(report['validation'].values(),key=lambda s:s['official_score'])
    (out/'production_selection.json').write_text(json.dumps(selection,indent=2))
    (out/'progress.json').write_text(json.dumps(dict(status='complete',selected=selected,heldout_test=report['heldout_test']),indent=2))
    print('HANDICAP FINAL',selected,report['heldout_baseline'],report['heldout_test'],'DELTA',report['delta'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='training')
    p.add_argument('--output',default='outputs/go_rank_handicap')
    p.add_argument('--sets-per-player',type=int,default=16)
    p.add_argument('--epochs',type=int,default=50)
    args=p.parse_args()
    with threadpool_limits(limits=6):main(args)
