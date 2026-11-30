"""Strict final test-v2 inference: rank 800 rows and player 1,600 rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from go_competition_submit import predict_rank,predict_identity,query_games

def validate(output,questions,candidates=None,rank=False):
    expected=['question_id','pred_rank'] if rank else ['question_id']+[f'top_{i}' for i in range(1,6)]
    if output.columns.tolist()!=expected:raise ValueError('Wrong output schema')
    if output.isna().any().any() or output.question_id.duplicated().any():raise ValueError('Missing/duplicate outputs')
    if len(output)!=len(questions) or set(output.question_id)!=set(questions.question_id):raise ValueError('Missing/extra question IDs')
    if rank:
        if not set(output.pred_rank)<={'D','C','B','A','1D','2D','3D','4D','5D','6D'}:raise ValueError('Invalid ranks')
    else:
        legal=set(candidates.player_id)
        for row in output.itertuples(index=False,name=None):
            if len(set(row[1:]))!=5 or not set(row[1:])<=legal:raise ValueError('Invalid top-5')
            prefix=row[0].split('_')[0]+'_p_'
            if not all(x.startswith(prefix) for x in row[1:]):raise ValueError('Cross-pool answer')

def main():
    p=argparse.ArgumentParser();p.add_argument('--test-dir',default='tests');p.add_argument('--output-dir',default='outputs/aicup_final2026/submissions');p.add_argument('--workers',type=int,default=8);p.add_argument('--task',choices=['both','rank','player'],default='both');p.add_argument('--rank-selection',default=None);args=p.parse_args()
    test=Path(args.test_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    cache=out.parent/'inference_cache';cache.mkdir(exist_ok=True);os.environ['AICUP_FEATURE_CACHE']=str(cache)
    torch.set_num_threads(6)
    latest=Path('outputs/aicup_final2026/rank_best_release/production_selection.json')
    rank_selection=Path(args.rank_selection) if args.rank_selection else latest if latest.exists() else Path('outputs/aicup_final2026/rank_calibration/production_selection.json')
    if args.rank_selection and not rank_selection.exists():raise FileNotFoundError(rank_selection)
    if not rank_selection.exists():rank_selection=Path('outputs/go_rank_hd_cnn/production_selection.json')
    selection=json.loads(rank_selection.read_text())
    player_selection=Path('outputs/aicup_final2026/player_refined/results.json')
    if not player_selection.exists():player_selection=Path('outputs/aicup_final2026/player_v2/results.json')
    selected=json.loads(player_selection.read_text())['selected']
    small=json.loads(json.dumps(selection['identity']));small['covariance'].update(dimension=selected['dimension'],shrinkage=selected['shrinkage'])
    small['neural_weight']=selected['neural_weight']
    if 'neural_primary_model_dir' in selected:
        small['neural_primary_model_dir']=selected['neural_primary_model_dir']
        small['neural_secondary']={'model_dir':selected['neural_secondary_model_dir'],'fraction':selected['new_fraction']} if selected['new_fraction'] else None
    else:
        small['neural_primary_model_dir']='outputs/go_neural_recognition_seed778' if selected['new_fraction']==1 else 'outputs/go_neural_recognition'
        small['neural_secondary']=None if selected['new_fraction'] in [0.,1.] else {'model_dir':'outputs/go_neural_recognition_seed778','fraction':selected['new_fraction']}
    small['neural_tta_d4']=selected.get('neural_tta_d4',False)
    if selected['color_center']:small['color_direction_path']='outputs/aicup_final2026/player_v2/color_direction.npy'
    chosen={'rank':selection['rank'],'identity_original':selection['identity'],'identity_v2':small}
    (out.parent/'final_selection.json').write_text(json.dumps(chosen,indent=2))
    audit={'input_sha256':{},'outputs':{},'official_upload_performed':False}
    def read(name):
        f=test/name;audit['input_sha256'][name]=hashlib.sha256(f.read_bytes()).hexdigest();return pd.read_csv(f)
    if args.task in ['rank','both']:
        results=[]
        for split,prefix in [('public','pub_'),('private','priv_')]:
            q=read(f'rank_prediction_test_{split}.csv')
            if len(q)!=400 or not q.question_id.str.startswith(prefix).all():raise ValueError('Rank pool schema changed')
            if not set(q.num_games)<={5,10,15,20}:raise ValueError('Wrong rank query size')
            print('RANK',split,flush=True);pred=predict_rank(q,chosen['rank'],args.workers,split);validate(pred,q,rank=True);results.append(pred)
        final=pd.concat(results,ignore_index=True);sample=read('sample_submission_rank.csv')
        if set(final.question_id)!=set(sample.question_id):raise ValueError('Rank sample IDs mismatch')
        final=final.set_index('question_id').loc[sample.question_id].reset_index();final.to_csv(out/'submission_rank.csv',index=False)
        audit['outputs']['rank']={'rows':len(final),'sha256':hashlib.sha256((out/'submission_rank.csv').read_bytes()).hexdigest()}
    if args.task in ['player','both']:
        results=[]
        for version,split,prefix,nplayers,ngames in [('', 'public','pub_',400,100),('', 'private','priv_',400,100),('2','public','pub2_',600,10),('2','private','priv2_',600,10)]:
            q=read(f'player_identification_test{version}_{split}.csv');c=read(f'player_identification_candidates{version}_{split}.csv')
            if len(q)!=400 or not q.question_id.str.startswith(prefix).all():raise ValueError('Player question schema changed')
            counts=c.groupby('player_id').size()
            if len(counts)!=nplayers or not counts.eq(ngames).all() or not c.player_id.str.startswith(prefix+'p_').all():raise ValueError('Candidate pool schema mismatch')
            allowed={1,2,3,5} if version else {5,10,15,20}
            if not set(q.num_games)<=allowed:raise ValueError('Wrong query size')
            print('PLAYER',prefix,'gallery',nplayers,'x',ngames,flush=True)
            pred=predict_identity(q,c,small if version else chosen['identity_original'],args.workers);validate(pred,q,c);results.append(pred)
        final=pd.concat(results,ignore_index=True);sample=read('sample_submission_player_v2.csv')
        if len(final)!=1600 or set(final.question_id)!=set(sample.question_id):raise ValueError('Player v2 sample IDs mismatch')
        final=final.set_index('question_id').loc[sample.question_id].reset_index();final.to_csv(out/'submission_player.csv',index=False)
        audit['outputs']['player']={'rows':len(final),'sha256':hashlib.sha256((out/'submission_player.csv').read_bytes()).hexdigest()}
    (out/f'checks_{args.task}.json').write_text(json.dumps(audit,indent=2));print('VALIDATED',audit['outputs'],flush=True)

if __name__=='__main__':main()
