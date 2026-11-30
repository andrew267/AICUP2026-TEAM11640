"""Add a separately initialized, longer-trained recognizer; select on validation."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from go_competition_protocol import load_cache,episode,identity_metrics
from go_select_recognition import standardize_similarity
from go_improve_v2 import project_episode,covariance_similarity
from go_neural_recognition import Recognizer,evaluate

ROOT=Path('outputs/go_improve_v3')
NEW=Path('outputs/go_neural_recognition_seed778')


def main():
    if not (NEW/'validation_complete.json').exists():
        raise RuntimeError('Wait for the new recognizer training to finish before selecting ensembles')
    ROOT.mkdir(exist_ok=True)
    df,features,maps=load_cache()
    fitted=np.load('outputs/go_style_metric/fisher_metric.npz')
    base=json.loads(Path('outputs/go_improve_v2/selection.json').read_text())
    cov=base['identity']['covariance']
    val=episode(df,1,427)
    gallery,query=project_episode(val,features,fitted,cov['dimension'])
    gaussian=standardize_similarity(covariance_similarity(gallery,query,val['sizes'],cov['shrinkage'],cov['mode']))
    old=standardize_similarity(np.load('outputs/go_neural_recognition/best_identity_validation.npz')['similarity'])
    new=standardize_similarity(np.load(NEW/'best_identity_validation.npz')['similarity'])
    scores={}
    best=-1
    for weight in [.1,.25,.4,.5]:
        for fraction in [0.,.5,1.]:
            sim=(1-weight)*gaussian+weight*((1-fraction)*old+fraction*new)
            metrics=identity_metrics(np.argsort(-sim,axis=1))
            config=dict(neural_weight=weight,new_fraction=fraction)
            scores[json.dumps(config,sort_keys=True)]=metrics
            if metrics['official_score']>best:
                best=metrics['official_score'];selected=config
    report=dict(validation=scores,selected=selected,selection='validation only, frozen before evaluating test')
    (ROOT/'selection_frozen.json').write_text(json.dumps(report,indent=2))
    test=episode(df,2,913)
    gallery,query=project_episode(test,features,fitted,cov['dimension'])
    gaussian=standardize_similarity(covariance_similarity(gallery,query,test['sizes'],cov['shrinkage'],cov['mode']))
    old=standardize_similarity(np.load('outputs/go_neural_recognition/identity_test.npz')['similarity'])
    if selected['new_fraction']>0:
        ckpt=torch.load(NEW/'best_identity.pt',map_location='cpu',weights_only=True)
        model=Recognizer(ckpt['feature_dim'],ckpt['players']).cuda()
        model.load_state_dict(ckpt['state_dict'])
        normalizer=np.load(NEW/'normalizer.npz')
        _,sims,_,_=evaluate(model,test,features,maps,normalizer['mean'],normalizer['scale'],'cuda')
        new=standardize_similarity(sims[ckpt['metric']])
        np.savez(NEW/'identity_test.npz',similarity=sims[ckpt['metric']],names=test['names'])
    else:
        new=old
    weight,fraction=selected['neural_weight'],selected['new_fraction']
    sim=(1-weight)*gaussian+weight*((1-fraction)*old+fraction*new)
    result=identity_metrics(np.argsort(-sim,axis=1))
    np.savez(ROOT/'player_test.npz',similarity=sim,names=test['names'])
    previous=json.loads(Path('outputs/go_improve_v2/player_results.json').read_text())
    report.update(heldout_test=result,previous_heldout_test=previous['heldout_test'],
                  score_delta=result['official_score']-previous['heldout_test']['official_score'],public_score=None)
    (ROOT/'results.json').write_text(json.dumps(report,indent=2))
    base['identity'].update(neural_weight=weight,neural_secondary=dict(model_dir=str(NEW),fraction=fraction),
                            validation_selected=max(scores.values(),key=lambda x:x['official_score']),heldout_test=result)
    (ROOT/'selection.json').write_text(json.dumps(base,indent=2))
    print('V3 PLAYER',selected,result,'delta from V2',report['score_delta'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(6)
    with threadpool_limits(limits=6):
        main()
