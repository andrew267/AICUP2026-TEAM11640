"""Validation-selected improvements to the frozen disjoint-player benchmark.

No official/private labels are available or used. Holdout evaluation happens
once, after the selected config is written. Existing models remain untouched.
"""
from __future__ import annotations

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','6')
os.environ.setdefault('OMP_NUM_THREADS','6')
import argparse
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from go_competition_protocol import load_cache,episode,identity_metrics,rank_metrics,rank_decision
from go_select_recognition import standardize_similarity


def covariance_similarity(gallery,query,sizes,shrink,mode):
    """Predictive Gaussian mean likelihood with pooled full covariance."""
    center=gallery.mean(1)
    residual=gallery-center[:,None,:]
    cov=np.einsum('ngd,nge->nde',residual,residual)/(gallery.shape[1]-1)
    shared=cov.mean(0)
    if mode=='diagonal':
        covariance=(1-shrink)*cov.diagonal(axis1=1,axis2=2)+shrink*shared.diagonal()[None,:]
        covariance=np.maximum(covariance,1e-5)
        distance=((query[:,None,:]-center[None,:,:])**2/covariance[None,:,:]).sum(2)
        logdet=np.log(covariance).sum(1)
    else:
        covariance=(1-shrink)*cov+shrink*shared[None,:,:]
        ridge=.03*np.trace(shared)/len(shared)
        covariance=covariance+max(ridge,1e-6)*np.eye(len(shared))[None,:,:]
        # Batched eigenvalue inversion also guards floating point PSD errors.
        eigenvalue,eigenvector=np.linalg.eigh(covariance)
        eigenvalue=eigenvalue.clip(1e-6)
        inverse=np.einsum('nik,nk,njk->nij',eigenvector,1/eigenvalue,eigenvector)
        delta=query[:,None,:]-center[None,:,:]
        distance=np.einsum('qnd,nde,qne->qn',delta,inverse,delta,optimize=True)
        logdet=np.log(eigenvalue).sum(1)
    effective=1/(1/np.asarray(sizes)+1/gallery.shape[1])
    return (-.5*(effective[:,None]*distance+logdet[None,:])).astype(np.float32)


def project_episode(e,features,fitted,dimension):
    mean,scale,projection=fitted['mean'],fitted['scale'],fitted['projection'][:,:dimension]
    gallery=[]
    query=[]
    for g,q in zip(e['gallery'],e['query']):
        gallery.append(((np.asarray(features[g],np.float32)-mean)/scale)@projection)
        query.append((((np.asarray(features[q],np.float32)-mean)/scale)@projection).mean(0))
    return np.stack(gallery),np.stack(query)


def improve_player(out):
    df,features,_=load_cache()
    fitted=np.load('outputs/go_style_metric/fisher_metric.npz')
    val=episode(df,1,427)
    neural=np.load('outputs/go_neural_recognition/best_identity_validation.npz')['similarity']
    old=json.loads(Path('outputs/go_competition_models/selection.json').read_text())['identity']
    best=old['validation_selected']['official_score']
    selected={'kind':'existing','config':old}
    scores={}
    start=time.time()
    for dim in [32,64,128]:
        gallery,query=project_episode(val,features,fitted,dim)
        for mode in ['diagonal','full']:
            for shrink in [.25,.5,.75,1.]:
                sim=covariance_similarity(gallery,query,val['sizes'],shrink,mode)
                for neural_weight in [0.,.1,.25]:
                    combined=(1-neural_weight)*standardize_similarity(sim)+neural_weight*standardize_similarity(neural)
                    score=identity_metrics(np.argsort(-combined,axis=1))
                    config=dict(dimension=dim,mode=mode,shrinkage=shrink,neural_weight=neural_weight)
                    scores[json.dumps(config,sort_keys=True)]=score
                    if score['official_score']>best:
                        best=score['official_score']
                        selected=dict(kind='covariance',config=config)
                        print('PLAYER NEW VALIDATION BEST',selected,best,flush=True)
        print('PLAYER dimension complete',dim,'minutes',(time.time()-start)/60,flush=True)
    report=dict(task='player',selection_protocol='All configurations selected using validation players only; same frozen 400-player holdout as prior models',
                previous_validation=old['validation_selected'],selected=selected,validation=scores)
    (out/'player_selection_frozen.json').write_text(json.dumps(report,indent=2))
    if selected['kind']=='covariance':
        test=episode(df,2,913)
        config=selected['config']
        gallery,query=project_episode(test,features,fitted,config['dimension'])
        sim=covariance_similarity(gallery,query,test['sizes'],config['shrinkage'],config['mode'])
        nt=np.load('outputs/go_neural_recognition/identity_test.npz')['similarity']
        w=config['neural_weight']
        sim=(1-w)*standardize_similarity(sim)+w*standardize_similarity(nt)
        result=identity_metrics(np.argsort(-sim,axis=1))
        np.savez(out/'player_test.npz',similarity=sim,names=test['names'])
    else:
        result=old['heldout_test']
    report.update(heldout_test=result,previous_heldout_test=old['heldout_test'],
                  score_delta=result['official_score']-old['heldout_test']['official_score'],seconds=time.time()-start,public_score=None)
    (out/'player_results.json').write_text(json.dumps(report,indent=2))
    print('PLAYER FINAL',selected,result,'DELTA',report['score_delta'],flush=True)


def cnn_probabilities(e,cache,model,out,name):
    from aicup_assignment.features import rank_features
    from aicup_assignment.infer import rank_probabilities
    path=out/f'cnn_{name}.npz'
    if path.exists():
        return np.load(path)['probability']
    sets=e['query']
    indices=np.concatenate(sets)
    probabilities=[]
    for start in range(0,len(indices),64):
        arrays=[rank_features(cache.get(int(i))[0]) for i in indices[start:start+64]]
        probabilities.append(rank_probabilities(model,arrays))
    probabilities=np.concatenate(probabilities)
    ends=np.r_[0,np.cumsum([len(g) for g in sets])]
    logits=np.stack([np.log(probabilities[ends[i]:ends[i+1]].clip(1e-10)).mean(0) for i in range(len(sets))])
    # Mean log probabilities avoid making confidence depend directly on query size.
    np.savez(path,probability=logits)
    return logits


def improve_rank(out,weights='outputs/aicup_assignment/rank_disjoint/best_model.pth'):
    import sys
    sys.path.insert(0,str(Path('aicup_assignment').resolve()))
    from features import Cache
    from infer import load_model
    from train import setup
    from xgboost import XGBClassifier
    from go_competition_protocol import pooled_features
    setup()
    df,features,_=load_cache()
    cache=Cache('outputs/aicup_assignment/full_features')
    assert np.array_equal(df.game_id,cache.df.game_id)
    model=load_model('rank',weights)
    val=episode(df,1,427)
    cnn=cnn_probabilities(val,cache,model,out,'validation')
    xgb=XGBClassifier()
    xgb.load_model('outputs/go_rank_competition/best_rank_xgb.json')
    xgb.set_params(device='cpu')
    xp=xgb.predict_proba(pooled_features(features,val['query']))
    sp=np.load('outputs/go_rank_set_network/validation.npz')['probability']
    old=json.loads(Path('outputs/go_competition_models/selection.json').read_text())['rank']
    best=old['validation_selected']['official_score']
    selected=dict(kind='existing',weights=old['weights'],decision=old['decision_rule'])
    scores={}
    for temp in [.5,1.,2.]:
        logits=cnn/temp
        cp=np.exp(logits-logits.max(1,keepdims=True))
        cp/=cp.sum(1,keepdims=True)
        for cw in [.25,.5,.75,1.]:
            for sw in [0.,.5,1.]:
                p=cw*cp+(1-cw)*(sw*sp+(1-sw)*xp)
                for decision in ['argmax','expected_score']:
                    prediction=p.argmax(1) if decision=='argmax' else rank_decision(p)
                    metrics=rank_metrics(val['rank'],prediction)
                    config=dict(kind='cnn_blend',temperature=temp,cnn_weight=cw,set_fraction=sw,decision=decision)
                    scores[json.dumps(config,sort_keys=True)]=metrics
                    if metrics['official_score']>best:
                        best=metrics['official_score']
                        selected=config
                        print('RANK NEW VALIDATION BEST',config,best,flush=True)
    report=dict(task='rank',selected=selected,validation=scores,previous_validation=old['validation_selected'])
    new_dir=Path('outputs/go_neural_recognition_seed778')
    if (new_dir/'validation_complete.json').exists():
        new_probability=np.load(new_dir/'best_rank_validation.npz')['probability']
        core=dict(selected)
        if core['kind']=='cnn_blend':
            logits=cnn/core['temperature']
            cp=np.exp(logits-logits.max(1,keepdims=True));cp/=cp.sum(1,keepdims=True)
            base_probability=core['cnn_weight']*cp+(1-core['cnn_weight'])*(core['set_fraction']*sp+(1-core['set_fraction'])*xp)
        else:
            base_probability=.5*xp+.5*sp
        for w in [.25,.5]:
            p=(1-w)*base_probability+w*new_probability
            for decision in ['argmax','expected_score']:
                pred=p.argmax(1) if decision=='argmax' else rank_decision(p)
                metrics=rank_metrics(val['rank'],pred)
                candidate={**core,'recognizer_weight':w,'decision':decision}
                scores[json.dumps(candidate,sort_keys=True)]=metrics
                if metrics['official_score']>best:
                    best=metrics['official_score'];selected=candidate
        report.update(selected=selected,validation=scores)
    (out/'rank_selection_frozen.json').write_text(json.dumps(report,indent=2))
    if selected['kind']=='cnn_blend' or selected.get('recognizer_weight',0)>0:
        test=episode(df,2,913)
        xp=xgb.predict_proba(pooled_features(features,test['query']))
        sp=np.load('outputs/go_rank_set_network/test.npz')['probability']
        if selected['kind']=='cnn_blend':
            logits=cnn_probabilities(test,cache,model,out,'test')/selected['temperature']
            cp=np.exp(logits-logits.max(1,keepdims=True)); cp/=cp.sum(1,keepdims=True)
            cw,sw=selected['cnn_weight'],selected['set_fraction']
            p=cw*cp+(1-cw)*(sw*sp+(1-sw)*xp)
        else:
            p=.5*xp+.5*sp
        if selected.get('recognizer_weight',0)>0:
            import torch
            from go_neural_recognition import Recognizer,embed_indices
            ckpt=torch.load(new_dir/'best_rank.pt',map_location='cpu',weights_only=True)
            net=Recognizer(ckpt['feature_dim'],ckpt['players']).cuda()
            net.load_state_dict(ckpt['state_dict'])
            normalizer=np.load(new_dir/'normalizer.npz')
            _,_,maps=load_cache()
            _,np_game=embed_indices(net,np.concatenate(test['query']),features,maps,normalizer['mean'],normalizer['scale'],'cuda')
            ends=np.r_[0,np.cumsum(test['sizes'])]
            np_set=np.stack([np_game[ends[i]:ends[i+1]].mean(0) for i in range(400)])
            w=selected['recognizer_weight'];p=(1-w)*p+w*np_set
        pred=p.argmax(1) if selected['decision']=='argmax' else rank_decision(p)
        result=rank_metrics(test['rank'],pred)
        np.savez(out/'rank_test.npz',probability=p,prediction=pred,true_rank=test['rank'])
    else:
        result=old['heldout_test']
    report.update(heldout_test=result,previous_heldout_test=old['heldout_test'],
                  score_delta=result['official_score']-old['heldout_test']['official_score'],public_score=None)
    (out/'rank_results.json').write_text(json.dumps(report,indent=2))
    print('RANK FINAL',selected,result,'DELTA',report['score_delta'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['rank','player'],required=True)
    p.add_argument('--output',default='outputs/go_improve_v2')
    p.add_argument('--cnn-weights',default='outputs/aicup_assignment/rank_disjoint/best_model.pth')
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=6):
        if args.task=='player':
            improve_player(out)
        else:
            improve_rank(out,args.cnn_weights)
