"""Validation-only comparison of final-epoch CNN and D4, on the corrected protocol."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from go_benchmark import CLASSES
from go_competition_protocol import load_cache,rank_metrics,rank_decision
from go_rank_samecolor import samecolor_episode,probability_hd
from go_rank_conditioned import ConditionedRank,loader,predict

ROOT=Path('outputs/aicup_final2026/rank_samecolor_refine')

def main():
    p=argparse.ArgumentParser();p.add_argument('--base-selection',required=True);args=p.parse_args();ROOT.mkdir(exist_ok=True);torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    source_path=Path(args.base_selection);source=json.loads(source_path.read_text());base_dir=source_path.parent;weight=source['rank']['weights'].get('conditional_cnn',0)
    if not weight:(ROOT/'results.json').write_text(json.dumps(dict(selected=False,reason='No independent CNN branch in chosen latent ensemble')));return
    df,f,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');colors=df.color.eq('B').to_numpy(np.float32);labels=df['rank'].map(dict(zip(CLASSES,range(10)))).to_numpy();val=samecolor_episode(df,hd,1,20261124)
    def control(tag):
        if base_dir.name=='rank_latent_bags':return np.load(base_dir/('validation.npz' if tag=='validation' else 'heldout.npz'))['probability']
        if tag=='test':return np.load(base_dir/'heldout.npz')['probability']
        s=json.loads((base_dir/'selection_frozen.json').read_text())['selected'];a=s['samecolor_set_weight'];b=s['conditioned_cnn_weight']
        return (1-b)*((1-a)*np.load(base_dir/'old_validation.npz')['probability']+a*np.load(base_dir/'summary_validation.npz')['probability'])+b*np.load(base_dir/'conditioned_validation.npz')['probability']
    original=control('validation');old_cp=np.load('outputs/aicup_final2026/rank_samecolor/conditioned_validation.npz')['probability'];reference=rank_metrics(val['rank'],rank_decision(original));best=reference['official_score'];chosen=None;trials={}
    state=torch.load('outputs/aicup_final2026/rank_conditioned/last.pt',map_location='cpu',weights_only=True);latest=ROOT/'latest_ema.pt';torch.save(state['ema'],latest);del state
    ids=np.unique(np.concatenate(val['query']));sets=[np.searchsorted(ids,s) for s in val['query']]
    for name,path,tta in [('first_d4',Path('outputs/aicup_final2026/rank_samecolor/conditioned_backbone.pt'),True),('last',latest,False),('last_d4',latest,True)]:
        cache=ROOT/(name+'_validation.npz')
        if cache.exists():lp=np.load(cache)['logits']
        else:
            net=ConditionedRank().eval().cuda();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));lp=predict(net,loader(ids,colors,hd,labels,128,4),sets,tta);np.savez(cache,logits=lp);del net;torch.cuda.empty_cache()
        prob=softmax(lp/.5,axis=1);final=original+weight*(prob-old_cp);score=rank_metrics(val['rank'],rank_decision(final));trials[name]=score;print('FIXED-COLOR CNN VARIANT',name,score,flush=True)
        if score['official_score']>best:best=score['official_score'];chosen=dict(name=name,weights_path=str(path),tta_d4=tta,temperature=.5,validation=score);best_val=final
    (ROOT/'selection_frozen.json').write_text(json.dumps(dict(reference=reference,selected=chosen,trials=trials),indent=2))
    if chosen is None:(ROOT/'results.json').write_text(json.dumps(dict(selected=False,reference=reference,trials=trials),indent=2));print('NO REFINEMENT SELECTED',flush=True);return
    np.savez(ROOT/'validation.npz',probability=best_val,labels=val['rank']);test=samecolor_episode(df,hd,2,20261125);ids=np.unique(np.concatenate(test['query']));sets=[np.searchsorted(ids,s) for s in test['query']]
    net=ConditionedRank().eval().cuda();net.load_state_dict(torch.load(chosen['weights_path'],map_location='cpu',weights_only=True));lp=predict(net,loader(ids,colors,hd,labels,128,4),sets,chosen['tta_d4']);cp=softmax(lp/.5,axis=1);old=control('test');orig_cp=np.load('outputs/aicup_final2026/rank_samecolor/conditioned_test.npz')['probability'];prob=old+weight*(cp-orig_cp)
    result=dict(selected=chosen,previous_heldout=rank_metrics(test['rank'],rank_decision(old)),updated_heldout=rank_metrics(test['rank'],rank_decision(prob)),scope='Frozen validation selection under fixed-color protocol; reused player-disjoint holdout, not official score',public_score=None);(ROOT/'results.json').write_text(json.dumps(result,indent=2));np.savez(ROOT/'heldout.npz',probability=prob,labels=test['rank']);source['rank']['conditional_cnn'].update({k:chosen[k] for k in ['weights_path','temperature','tta_d4']});source['rank']['samecolor_cnn_refinement']=result;(ROOT/'production_selection.json').write_text(json.dumps(source,indent=2));print('REFINED RESULT',json.dumps(result),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
