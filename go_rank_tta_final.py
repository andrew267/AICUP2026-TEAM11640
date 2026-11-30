"""Check full D4 test-time averaging against the frozen non-TTA validation control."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from go_competition_protocol import load_cache,rank_decision,rank_metrics
from go_rank_handicap import query_episode,existing_probability
from go_rank_final2026 import softmax
from aicup_assignment.features import Cache,rank_features
from official_baseline.network import GoRankResNet

OUT=Path('outputs/aicup_final2026/rank_tta')
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
    df,features,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');cache=Cache('outputs/aicup_assignment/full_features')
    net=GoRankResNet();net.load_state_dict(torch.load('outputs/aicup_assignment/rank_disjoint_10epochs/best_model.pth',map_location='cpu',weights_only=True));net.eval().cuda()
    def tta(e,name):
        path=OUT/f'{name}_logp.npy'
        if path.exists():return np.load(path)
        ids=np.concatenate(e['query']);out=[]
        with torch.inference_mode():
            for i in range(0,len(ids),64):
                x=torch.from_numpy(np.stack([rank_features(cache.get(int(j))[0]) for j in ids[i:i+64]])).float().cuda();p=0
                for k in range(4):
                    for flip in [False,True]:
                        xx=torch.rot90(x,k,(-2,-1))
                        if flip:xx=xx.flip(-1)
                        with torch.autocast('cuda',dtype=torch.bfloat16):p=p+net(xx.contiguous()).float().softmax(1)/8
                out.append(p.cpu().numpy())
                if i%640==0:print('D4',name,i,len(ids),flush=True)
        p=np.concatenate(out);ends=np.r_[0,np.cumsum([len(g) for g in e['query']])];lp=np.stack([np.log(p[ends[i]:ends[i+1]].clip(1e-10)).mean(0) for i in range(len(e['query']))]);np.save(path,lp);return lp
    val=query_episode(df,hd,1,20261104);lp=tta(val,'validation')
    hp=.25*existing_probability(features,val['query'])+.75*np.load('outputs/go_rank_handicap/summary_validation.npz')['probability']
    control=json.loads(Path('outputs/aicup_final2026/rank_calibration/results.json').read_text());best=control['validation_score'];selected=None;scores={}
    for temp in [.35,.2,.5,.75,1.]:
        for w in [.6,.5,.7,.8,.9,1.]:
            m=rank_metrics(val['rank'],rank_decision((1-w)*hp+w*softmax(lp/temp)));scores[f'{temp}:{w}']=m
            if m['official_score']>best:best=m['official_score'];selected=dict(temperature=temp,cnn_weight=w)
    result=dict(change='full eight-way D4 test-time probability averaging',selected=selected,validation_score=best,control_validation=control['validation_score'],validation=scores)
    (OUT/'selection_frozen.json').write_text(json.dumps(result,indent=2))
    source=json.loads(Path('outputs/aicup_final2026/rank_calibration/production_selection.json').read_text())
    if selected:
        test=query_episode(df,hd,2,20261105);testp=tta(test,'heldout');hp=np.load('outputs/go_rank_handicap/test_predictions.npz')['probability'];w=selected['cnn_weight']
        result['heldout_final']=rank_metrics(test['rank'],rank_decision((1-w)*hp+w*softmax(testp/selected['temperature'])))
        source['rank']['weights']={'xgb':.125*(1-w),'set_network':.125*(1-w),'handicap_set':.75*(1-w),'cnn_rank':w};source['rank']['weights']={k:v for k,v in source['rank']['weights'].items() if v>0}
        source['rank']['cnn'].update(temperature=selected['temperature'],tta_d4=True);source['rank']['heldout_test']=result['heldout_final']
    else:result['heldout_final']=control['heldout_final'];result['adopted']=False
    (OUT/'results.json').write_text(json.dumps(result,indent=2));(OUT/'production_selection.json').write_text(json.dumps(source,indent=2));print('D4 FINAL',json.dumps({k:v for k,v in result.items() if k!='validation'}),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=6):main()
