"""New 2026-11-24 HD-aware XGBoost training and validation-selected rank fusion."""
import json
from pathlib import Path
import numpy as np
import torch
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
from go_competition_protocol import load_cache,groups_for,rank_decision,rank_metrics
from go_rank_handicap import query_episode,pooled_handicap,existing_probability,probabilities
from go_rank_set_network import SetRankNet

OUT=Path('outputs/aicup_final2026/rank_update')
def softmax(x):
    p=np.exp(x-x.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
    df,features,_=load_cache();hd=np.load('outputs/go_rank_handicap/handicap.npy')
    val=query_episode(df,hd,1,20261104);test=query_episode(df,hd,2,20261105)
    cfg=dict(n_estimators=500,max_depth=4,learning_rate=.05,min_child_weight=8,subsample=.85,colsample_bytree=.65,reg_lambda=20,tree_method='hist',device='cuda',max_bin=128,objective='multi:softprob',eval_metric='mlogloss',early_stopping_rounds=40,random_state=20261124,n_jobs=6)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
    xv=pooled_handicap(features,val['query'],hd,'summary')
    path=OUT/'hd_xgb.json'
    model=XGBClassifier(**cfg)
    if path.exists():model.load_model(path)
    else:
        rng=np.random.default_rng(20261124);sets=[];labels=[]
        classes=['D','C','B','A','1D','2D','3D','4D','5D','6D']
        for pid,idx in groups_for(df,0).items():
            idx=idx[hd[idx]<=1]
            if len(idx)<5:continue
            for _ in range(6):
                n=min(int(rng.integers(5,21)),len(idx));sets.append(rng.choice(idx,n,replace=False));labels.append(classes.index(df['rank'].iloc[idx[0]]))
        x=pooled_handicap(features,sets,hd,'summary');y=np.array(labels)
        print('TRAIN NEW HD XGB',x.shape,'validation',xv.shape,flush=True)
        model.fit(x,y,eval_set=[(xv,val['rank'])],verbose=25)
        model.save_model(path);(OUT/'training_history.json').write_text(json.dumps(model.evals_result(),indent=2));del x
    model.set_params(device='cpu')
    new_val=model.predict_proba(xv)
    source=json.loads(Path('outputs/go_rank_hd_cnn/production_selection.json').read_text())
    def old_probability(e,which):
        base=existing_probability(features,e['query']);normal=np.load('outputs/go_rank_handicap/summary_normalizer.npz')
        ck=torch.load('outputs/go_rank_handicap/summary_best.pt',map_location='cpu',weights_only=True);net=SetRankNet(ck['dim']);net.load_state_dict(ck['state_dict'])
        x=pooled_handicap(features,e['query'],hd,'summary');hp=probabilities(net,((x-normal['mean'])/normal['scale']).clip(-8,8),'cpu')
        saved=np.load(f'outputs/go_rank_hd_cnn/cnn_{which}_hd.npz');logits=saved['logits'] if 'logits' in saved.files else saved[saved.files[0]]
        return .5*(.25*base+.75*hp)+.5*softmax(logits/.5)
    old=old_probability(val,'validation');scores={};selected=0.;best=-1
    for weight in [0.,.1,.25,.5,.75,1.]:
        m=rank_metrics(val['rank'],rank_decision((1-weight)*old+weight*new_val));scores[str(weight)]=m
        if m['official_score']>best:best=m['official_score'];selected=weight
    (OUT/'selection_frozen.json').write_text(json.dumps(dict(selected_weight=selected,validation=scores),indent=2))
    xt=pooled_handicap(features,test['query'],hd,'summary');new_test=model.predict_proba(xt);old_test=old_probability(test,'test')
    result=dict(trained_on='2026-11-24',change='New HD-aware XGBoost on 6 sampled 5-20 game bags per eligible training player, added to previous HD+CNN ensemble',validation=scores,selected_weight=selected,best_iteration=int(model.best_iteration),heldout_prior=rank_metrics(test['rank'],rank_decision(old_test)),heldout_final=rank_metrics(test['rank'],rank_decision((1-selected)*old_test+selected*new_test)),heldout_note='Same 395-player benchmark previously inspected; not a fresh untouched test',public_score=None)
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    source['rank']['weights']={k:w*(1-selected) for k,w in source['rank']['weights'].items() if w*(1-selected)>0}
    if selected:source['rank']['weights']['hd_xgb']=selected;source['rank']['hd_xgb_model_path']=path.as_posix()
    source['rank']['heldout_test']=result['heldout_final'];source['rank']['update_20261124']=result['change']
    (OUT/'production_selection.json').write_text(json.dumps(source,indent=2));print('NEW RANK FINAL',json.dumps(result),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=6):main()
