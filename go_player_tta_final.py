"""Validate and freeze eight-view identity inference; retain non-TTA if it wins."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from go_competition_protocol import load_cache
from go_player_v2_final import design,projected,metrics
from go_competition_submit import neural_vectors
from go_improve_v2 import covariance_similarity
from go_select_recognition import standardize_similarity
from go_style_metric import ranking
OUT=Path('outputs/aicup_final2026/player_tta')
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
    df,features,maps=load_cache();e=design(df);ids=np.unique(np.concatenate(e['gallery']+e['val']+e['test']));loc={int(j):i for i,j in enumerate(ids)}
    vectors=[]
    for label,folder in [('base','outputs/go_neural_recognition_seed778'),('fewshot','outputs/aicup_final2026/fewshot_neural')]:
        path=OUT/f'{label}_embeddings.npz'
        if path.exists():v=np.load(path)['embedding']
        else:v,_,_=neural_vectors(np.asarray(features[ids],np.float32),np.asarray(maps[ids]),'identity',folder,tta_d4=True);np.savez_compressed(path,embedding=v,ids=ids)
        vectors.append(v);print('D4 embedded',label,flush=True)
    fitted=np.load('outputs/go_style_metric/fisher_metric.npz');direction=np.load('outputs/aicup_final2026/player_v2/color_direction.npy')
    def similarities(subset):
        g,q=projected(e,df,features,fitted,64,direction,subset);cov=standardize_similarity(covariance_similarity(g,q,np.array([len(x) for x in e[subset]]),.75,'full'));nn=[]
        for v in vectors:
            gallery=np.stack([v[[loc[int(i)] for i in x]].mean(0) for x in e['gallery']]);query=np.stack([v[[loc[int(i)] for i in x]].mean(0) for x in e[subset]]);nn.append(standardize_similarity(ranking(query,gallery,'euclidean')[1]))
        return cov,nn
    cv,nv=similarities('val');control=json.loads(Path('outputs/aicup_final2026/player_refined/results.json').read_text());best=control['validation_score'];selected=None;scores={}
    for w in [.6,.4,.5,.7,.8,1.]:
        for f in [0.,.25,.5,.75,1.]:
            score=metrics((1-w)*cv+w*((1-f)*nv[0]+f*nv[1]),e['val_truth']);scores[f'{w}:{f}']=score
            if score['score']>best:best=score['score'];selected={**control['selected'],'neural_weight':w,'new_fraction':f,'neural_tta_d4':True}
    frozen=dict(validation_score=best,selected=selected or control['selected'],adopted_tta=selected is not None,validation=scores)
    (OUT/'selection_frozen.json').write_text(json.dumps(frozen,indent=2))
    if selected:
        ct,nt=similarities('test');w,f=selected['neural_weight'],selected['new_fraction'];held=metrics((1-w)*ct+w*((1-f)*nt[0]+f*nt[1]),e['test_truth'])
    else:held=control['heldout']
    result={**frozen,'heldout':held,'previous_validation':control['validation_score'],'previous_heldout':control['heldout']['score'],'protocol':control['protocol'],'public_score':None}
    (OUT/'results.json').write_text(json.dumps(result,indent=2));print('PLAYER TTA FINAL',json.dumps({k:v for k,v in result.items() if k!='validation'}),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=6):main()
