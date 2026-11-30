"""Select a new few-shot neural fusion using validation queries only."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from go_competition_protocol import load_cache
from go_competition_submit import neural_vectors
from go_player_v2_final import design,projected,metrics
from go_improve_v2 import covariance_similarity
from go_select_recognition import standardize_similarity
from go_style_metric import ranking

OUT=Path('outputs/aicup_final2026/player_refined')
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
    df,features,maps=load_cache();e=design(df);ids=np.unique(np.concatenate(e['gallery']+e['val']+e['test']));loc={int(j):i for i,j in enumerate(ids)}
    old=np.load('outputs/aicup_final2026/player_v2/new_embeddings.npz')['embedding']
    assert len(old)==len(ids)
    path=OUT/'embeddings.npz'
    if path.exists():new=np.load(path)['embedding']
    else:
        new,_,_=neural_vectors(np.asarray(features[ids],np.float32),np.asarray(maps[ids]),'identity','outputs/aicup_final2026/fewshot_neural');np.savez_compressed(path,embedding=new,ids=ids)
    fitted=np.load('outputs/go_style_metric/fisher_metric.npz');direction=np.load('outputs/aicup_final2026/player_v2/color_direction.npy')
    def similarities(subset):
        g,q=projected(e,df,features,fitted,64,direction,subset);cov=standardize_similarity(covariance_similarity(g,q,np.array([len(x) for x in e[subset]]),.75,'full'))
        neural=[]
        for v in [old,new]:
            gallery=np.stack([v[[loc[int(i)] for i in x]].mean(0) for x in e['gallery']]);query=np.stack([v[[loc[int(i)] for i in x]].mean(0) for x in e[subset]])
            neural.append(standardize_similarity(ranking(query,gallery,'euclidean')[1]))
        return cov,neural
    cv,nv=similarities('val');scores={};best=-1;selected=None
    for w in [.6,.4,.5,.7,.8,1.]:
        for f in [0.,.25,.5,.75,1.]:
            sim=(1-w)*cv+w*((1-f)*nv[0]+f*nv[1]);m=metrics(sim,e['val_truth']);scores[f'{w}:{f}']=m
            if m['score']>best:best=m['score'];selected=dict(dimension=64,color_center=True,shrinkage=.75,neural_weight=w,new_fraction=f,neural_primary_model_dir='outputs/go_neural_recognition_seed778',neural_secondary_model_dir='outputs/aicup_final2026/fewshot_neural')
    (OUT/'selection_frozen.json').write_text(json.dumps(dict(selected=selected,validation=scores),indent=2))
    ct,nt=similarities('test');w,f=selected['neural_weight'],selected['new_fraction'];final=metrics((1-w)*ct+w*((1-f)*nt[0]+f*nt[1]),e['test_truth'])
    result=dict(selected=selected,validation_score=best,heldout=final,previous_validation=.40367172807319,previous_heldout=.4055665051009619,protocol='same 600 shared unseen gallery identities, disjoint validation/held-out query identities; validation only for selection; nested 1,2,3,5 queries',public_score=None)
    (OUT/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=6):main()
