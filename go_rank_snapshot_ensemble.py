"""Check a fixed equal-weight early/late D4 snapshot average on validation first."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from go_benchmark import CLASSES
from go_competition_protocol import load_cache,rank_metrics,rank_decision
from go_rank_samecolor import samecolor_episode
from go_rank_conditioned import ConditionedRank,loader,predict

ROOT=Path('outputs/aicup_final2026/rank_snapshot_ensemble')
def main():
    ROOT.mkdir(exist_ok=True);torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    source=json.loads(Path('outputs/aicup_final2026/rank_samecolor_refine/production_selection.json').read_text());w=source['rank']['weights']['conditional_cnn'];df,_,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy');val=samecolor_episode(df,hd,1,20261124)
    old=np.load('outputs/aicup_final2026/rank_latent_bags/validation.npz')['probability'];cp=np.load('outputs/aicup_final2026/rank_samecolor/conditioned_validation.npz')['probability'];first=softmax(np.load('outputs/aicup_final2026/rank_samecolor_refine/first_d4_validation.npz')['logits']/.5,axis=1);last=softmax(np.load('outputs/aicup_final2026/rank_samecolor_refine/last_d4_validation.npz')['logits']/.5,axis=1);final=old+w*(.5*first+.5*last-cp)
    score=rank_metrics(val['rank'],rank_decision(final));reference=json.loads(Path('outputs/aicup_final2026/rank_samecolor_refine/results.json').read_text())['selected']['validation']
    selection=dict(validation=score,reference=reference,selected=score['official_score']>reference['official_score'],early_fraction=.5,late_fraction=.5,tta_d4=True);(ROOT/'selection_frozen.json').write_text(json.dumps(selection,indent=2));print('SNAPSHOT SELECTION',selection,flush=True)
    if not selection['selected']:return
    np.savez(ROOT/'validation.npz',probability=final,labels=val['rank']);test=samecolor_episode(df,hd,2,20261125);ids=np.unique(np.concatenate(test['query']));sets=[np.searchsorted(ids,s) for s in test['query']];colors=df.color.eq('B').to_numpy(np.float32);labels=df['rank'].map(dict(zip(CLASSES,range(10)))).to_numpy();net=ConditionedRank().eval().cuda();net.load_state_dict(torch.load('outputs/aicup_final2026/rank_samecolor/conditioned_backbone.pt',map_location='cpu',weights_only=True));lp=predict(net,loader(ids,colors,hd,labels,128,4),sets,True);early=softmax(lp/.5,axis=1)
    baseline=np.load('outputs/aicup_final2026/rank_latent_bags/heldout.npz')['probability'];origcp=np.load('outputs/aicup_final2026/rank_samecolor/conditioned_test.npz')['probability'];refined=np.load('outputs/aicup_final2026/rank_samecolor_refine/heldout.npz')['probability'];prob=.5*refined+.5*(baseline+w*(early-origcp));np.savez(ROOT/'heldout.npz',probability=prob,labels=test['rank'])
    report=dict(selected=selection,previous_heldout=rank_metrics(test['rank'],rank_decision(refined)),updated_heldout=rank_metrics(test['rank'],rank_decision(prob)),scope='Equal-weight early/late D4 snapshots, selected on validation before reused local heldout; no official score.',public_score=None);(ROOT/'results.json').write_text(json.dumps(report,indent=2));source['rank']['weights']['conditional_cnn']=w*.5;source['rank']['weights']['conditional_cnn_early']=w*.5;source['rank']['conditional_cnn_early']=dict(weights_path='outputs/aicup_final2026/rank_samecolor/conditioned_backbone.pt',temperature=.5,tta_d4=True);source['rank']['snapshot_experiment']=report;(ROOT/'production_selection.json').write_text(json.dumps(source,indent=2));print('SNAPSHOT RESULT',json.dumps(report),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
