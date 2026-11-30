from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier

from go_benchmark import CLASSES
from go_recognition_features import batch_extract
from go_competition_protocol import pooled_features, rank_decision
from go_neural_recognition import Recognizer, embed_indices
from go_rank_set_network import SetRankNet
from go_style_metric import ranking
from go_select_recognition import standardize_similarity


def query_games(questions, min_games=5, max_games=20):
    jobs, sets = [], []
    if questions.question_id.duplicated().any():
        raise ValueError('Duplicate question_id.')
    for row in questions.itertuples(index=False):
        count = int(row.num_games)
        if not min_games <= count <= max_games:
            raise ValueError(f'Expected {min_games}-{max_games} games in {row.question_id}')
        indices = []
        for i in range(1, count + 1):
            sgf, color = getattr(row, f'sgf_{i}'), getattr(row, f'color_{i}')
            if not isinstance(sgf, str) or not sgf.strip() or color not in ['B', 'W']:
                raise ValueError(f'Missing/invalid game {i} in {row.question_id}')
            indices.append(len(jobs))
            jobs.append((sgf, color))
        sets.append(np.array(indices))
    return jobs, sets


def extract_jobs(jobs, workers):
    cache_root=os.environ.get('AICUP_FEATURE_CACHE')
    cache=None
    if cache_root:
        digest=hashlib.sha256(Path('go_recognition_features.py').read_bytes())
        digest.update(json.dumps(jobs).encode())
        cache=Path(cache_root)/('features_'+digest.hexdigest()[:24]+'.npz')
        cache.parent.mkdir(parents=True,exist_ok=True)
        if cache.exists():
            with np.load(cache) as saved:return saved['features'],saved['maps']
    batches = [jobs[i:i + 250] for i in range(0, len(jobs), 250)]
    fs, ms = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f, m, invalid in pool.map(batch_extract, batches):
            if invalid:
                raise ValueError('Invalid moves found in official input.')
            fs.append(f.astype(np.float16).astype(np.float32))
            ms.append(m)
    result=np.concatenate(fs),np.concatenate(ms)
    if cache is not None:np.savez_compressed(cache,features=result[0],maps=result[1])
    return result


def neural_vectors(features, maps, kind, model_dir=None, tta_d4=False):
    root = Path(model_dir or 'outputs/go_neural_recognition')
    cache=None
    if os.environ.get('AICUP_FEATURE_CACHE'):
        digest=hashlib.sha256((root/f'best_{kind}.pt').read_bytes())
        digest.update(str(tta_d4).encode())
        digest.update((root/'normalizer.npz').read_bytes());digest.update(features.tobytes());digest.update(maps.tobytes())
        cache=Path(os.environ['AICUP_FEATURE_CACHE'])/('neural_'+digest.hexdigest()[:24]+'.npz')
        if cache.exists():
            saved=np.load(cache);return saved['embedding'],saved['probabilities'],str(saved['metric'])
    ckpt = torch.load(root / f'best_{kind}.pt', map_location='cpu', weights_only=True)
    normalizer = np.load(root / 'normalizer.npz')
    model = Recognizer(ckpt['feature_dim'], ckpt['players'])
    model.load_state_dict(ckpt['state_dict'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    if tta_d4:
        es=[];ps=[]
        for k in range(4):
            for flip in [False,True]:
                transformed=np.rot90(maps,k,axes=(-2,-1))
                if flip:transformed=np.flip(transformed,axis=-1)
                ee,pp=embed_indices(model,np.arange(len(features)),features,np.ascontiguousarray(transformed),normalizer['mean'],normalizer['scale'],device)
                es.append(ee);ps.append(pp)
        e=np.mean(es,axis=0);e=e/np.linalg.norm(e,axis=1,keepdims=True).clip(1e-8);p=np.mean(ps,axis=0)
    else:e,p=embed_indices(model,np.arange(len(features)),features,maps,normalizer['mean'],normalizer['scale'],device)
    mode=ckpt.get('metric','euclidean')
    if cache is not None:np.savez_compressed(cache,embedding=e,probabilities=p,metric=mode)
    return e,p,mode


def predict_rank(questions, selection, workers, split):
    if not questions.num_games.isin([5,10,15,20]).all():
        raise ValueError('Rank questions require 5/10/15/20 games')
    jobs, sets = query_games(questions)
    if any(len({jobs[int(i)][1] for i in indices})!=1 for indices in sets):
        raise ValueError('Rank question games must all have the same target color')
    features, maps = extract_jobs(jobs, workers)
    pooled = pooled_features(features, sets)
    outputs = {}
    for name in selection['weights']:
        if name == 'xgb':
            model = XGBClassifier()
            model.load_model('outputs/go_rank_competition/best_rank_xgb.json')
            model.set_params(device='cpu')
            outputs[name] = model.predict_proba(pooled)
        elif name == 'set_network':
            root = Path('outputs/go_rank_set_network')
            ckpt = torch.load(root / 'best_rank.pt', map_location='cpu', weights_only=True)
            model = SetRankNet(ckpt['dim']).eval()
            model.load_state_dict(ckpt['state_dict'])
            normalizer = np.load(root / 'normalizer.npz')
            x = ((pooled - normalizer['mean']) / normalizer['scale']).clip(-8, 8)
            with torch.no_grad():
                outputs[name] = model(torch.from_numpy(x)).softmax(1).numpy()
        elif name in ['handicap_set','samecolor_set']:
            from go_rank_handicap import pooled_handicap,read_handicap
            config=selection['handicap' if name=='handicap_set' else 'samecolor_set']
            root=Path(config['model_dir']);mode=config['mode']
            ckpt=torch.load(root/f'{mode}_best.pt',map_location='cpu',weights_only=True)
            model=SetRankNet(ckpt['dim']).eval();model.load_state_dict(ckpt['state_dict'])
            normalizer=np.load(root/f'{mode}_normalizer.npz')
            hd=np.array([read_handicap(s) for s,c in jobs],np.uint8)
            x=pooled_handicap(features,sets,hd,mode)
            x=((x-normalizer['mean'])/normalizer['scale']).clip(-8,8)
            with torch.no_grad():outputs[name]=model(torch.from_numpy(x)).softmax(1).numpy()
        elif name == 'latent_set':
            from go_rank_latent_bags import LatentRank,official_latents,bag_features
            from go_rank_handicap import read_handicap,probabilities
            config=selection['latent_set'];root=Path(config['model_dir'])
            latent=official_latents(jobs,config['encoder_path'])
            hd=np.array([read_handicap(s) for s,c in jobs],np.uint8)
            normalizer=np.load(root/'normalizer.npz');ckpt=torch.load(root/'best_rank.pt',map_location='cpu',weights_only=True)
            net=LatentRank(ckpt['dim']);net.load_state_dict(ckpt['state_dict'])
            x=((bag_features(latent,features,sets,hd)-normalizer['mean'])/normalizer['scale']).clip(-8,8)
            p=probabilities(net,x,'cpu');logits=np.log(p.clip(1e-12))/config['temperature']
            p=np.exp(logits-logits.max(1,keepdims=True));outputs[name]=p/p.sum(1,keepdims=True)
        elif name == 'hd_xgb':
            from go_rank_handicap import pooled_handicap,read_handicap
            model=XGBClassifier();model.load_model(selection['hd_xgb_model_path']);model.set_params(device='cpu')
            hd=np.array([read_handicap(s) for s,c in jobs],np.uint8)
            x=pooled_handicap(features,sets,hd,'summary')
            outputs[name]=model.predict_proba(x)
        elif name == 'neural':
            _, probabilities, _ = neural_vectors(features, maps, 'rank',selection.get('neural_model_dir'))
            outputs[name] = np.stack([probabilities[idx].mean(0) for idx in sets])
        elif name in ['cnn_rank','conditional_cnn','conditional_cnn_early']:
            from aicup_assignment.features import encode,decode,rank_features
            from official_baseline.network import GoRankResNet
            is_conditional=name!='cnn_rank'
            config=selection[name] if is_conditional else selection['cnn']
            if is_conditional:
                from go_rank_conditioned import ConditionedRank,game_log_probability
                from go_rank_handicap import read_handicap
                net=ConditionedRank()
            else:net=GoRankResNet()
            net.load_state_dict(torch.load(config['weights_path'],map_location='cpu',weights_only=True))
            device='cuda' if torch.cuda.is_available() else 'cpu'
            net.eval().to(device)
            arrays=[];probabilities=[]
            with torch.no_grad():
                for start in range(0,len(jobs),64):
                    arrays=[rank_features(decode(encode(s))[0]) for s,c in jobs[start:start+64]]
                    x=torch.from_numpy(np.stack(arrays)).float().to(device)
                    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                        if is_conditional:
                            meta=[]
                            for s,c in jobs[start:start+64]:
                                color=float(c=='B');h=read_handicap(s);meta.append([color,h,h*(2*color-1)])
                            logits=game_log_probability(net,x,torch.tensor(meta,dtype=torch.float32,device=device),config.get('tta_d4',False))
                        else:logits=net(x)
                        probabilities.append(logits.float().softmax(1).cpu().numpy())
            probabilities=np.concatenate(probabilities)
            logits=np.stack([np.log(probabilities[idx].clip(1e-10)).mean(0) for idx in sets])/config['temperature']
            p=np.exp(logits-logits.max(1,keepdims=True))
            outputs[name]=p/p.sum(1,keepdims=True)
        elif name == 'human_sl':
            from go_human_rank import policy_features
            root = Path('outputs/go_human_rank')
            records = dict(enumerate(jobs))
            fingerprint = hashlib.sha256(json.dumps(jobs).encode()).hexdigest()[:12]
            config = json.loads((root / 'results.json').read_text())
            human = policy_features(root, records, sets, config['samples_per_question'], f'official_{split}_{fingerprint}')
            model = joblib.load(root / 'calibration.joblib')
            outputs[name] = model.predict_proba(human)
        elif name in ['prototypes', 'known_player']:
            from go_rank_prototypes import prototype_probability
            root = Path('outputs/go_rank_prototypes' if name == 'prototypes' else 'outputs/go_known_player_rank')
            fitted = np.load(root / 'model.npz')
            config = json.loads((root / 'results.json').read_text())
            query = np.stack([features[idx].mean(0) for idx in sets])
            query = (query - fitted['mean']) / fitted['scale'] @ fitted['projection']
            outputs[name] = prototype_probability(query, fitted['gallery'], fitted['labels'], config['neighbors'], config['temperature'])
        elif name == 'board':
            from go_board_history import history_batch
            from go_board_rank import BoardRankNet, board_probabilities
            root = Path('outputs/go_board_rank')
            ckpt = torch.load(root / 'best_rank.pt', map_location='cpu', weights_only=True)
            model = BoardRankNet(ckpt['channels'], ckpt['blocks'])
            model.load_state_dict(ckpt['state_dict'])
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model.to(device).eval()
            normalizer = np.load(root / 'normalizer.npz')
            histories = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                batches = [jobs[i:i + 250] for i in range(0, len(jobs), 250)]
                for history, invalid in pool.map(history_batch, batches):
                    if invalid:
                        raise ValueError('Invalid SGF in board history inference.')
                    histories.append(history)
            histories = np.concatenate(histories)
            probabilities = board_probabilities(model, np.arange(len(jobs)), histories, features, normalizer['mean'], normalizer['scale'], device)
            outputs[name] = np.stack([probabilities[idx].mean(0) for idx in sets])
        else:
            raise ValueError(f'Unknown rank model {name}')
    probabilities = sum(weight * outputs[name] for name, weight in selection['weights'].items())
    pred = probabilities.argmax(1) if selection['decision_rule'] == 'argmax' else rank_decision(probabilities)
    return pd.DataFrame({'question_id': questions.question_id, 'pred_rank': np.array(CLASSES)[pred]})


def predict_identity(questions, candidates, selection, workers):
    jobs, sets = query_games(questions,min_games=1)
    qf, qm = extract_jobs(jobs, workers)
    gf, gm = extract_jobs(list(zip(candidates.sgf_content, candidates.color)), workers)
    names = sorted(candidates.player_id.unique())
    groups = [np.flatnonzero(candidates.player_id.eq(name)) for name in names]
    metric = np.load('outputs/go_style_metric/fisher_metric.npz')
    query = np.stack([qf[idx].mean(0) for idx in sets])
    gallery = np.stack([gf[idx].mean(0) for idx in groups])
    query, gallery = (query - metric['mean']) / metric['scale'], (gallery - metric['mean']) / metric['scale']
    dim = selection['fisher_dimension']
    if dim:
        projection = metric['projection'][:, :dim]
        query, gallery = query @ projection, gallery @ projection
    _, sim = ranking(query, gallery, selection['fisher_metric'])
    if selection.get('base') == 'gaussian':
        from go_style_gaussian import gaussian_similarity
        config = json.loads(Path('outputs/go_style_gaussian/results.json').read_text())
        projection = metric['projection'][:, :config['dimension']]
        all_gallery = ((gf - metric['mean']) / metric['scale']) @ projection
        all_query = ((qf - metric['mean']) / metric['scale']) @ projection
        gallery_vectors = np.stack([all_gallery[idx] for idx in groups])
        query_means = np.stack([all_query[idx].mean(0) for idx in sets])
        sim = gaussian_similarity(gallery_vectors, query_means, np.array([len(idx) for idx in sets]), config['shrinkage'])
    elif selection.get('base') == 'full_covariance':
        from go_improve_v2 import covariance_similarity
        config=selection['covariance']
        projection=metric['projection'][:,:config['dimension']]
        color_config=selection.get('color_direction_path')
        if color_config:
            direction=np.load(color_config)
            corrected_gf=gf-np.where(candidates.color.to_numpy()=='B',.5,-.5)[:,None]*direction
            corrected_qf=qf-np.array([.5 if c=='B' else -.5 for s,c in jobs])[:,None]*direction
        else:corrected_gf,corrected_qf=gf,qf
        all_gallery=((corrected_gf-metric['mean'])/metric['scale'])@projection
        all_query=((corrected_qf-metric['mean'])/metric['scale'])@projection
        gallery_vectors=np.stack([all_gallery[idx] for idx in groups])
        query_means=np.stack([all_query[idx].mean(0) for idx in sets])
        sim=covariance_similarity(gallery_vectors,query_means,np.array([len(idx) for idx in sets]),config['shrinkage'],config['mode'])
    weight = selection['neural_weight']
    sim = standardize_similarity(sim)
    if weight:
        qe, _, mode = neural_vectors(qf, qm, 'identity',selection.get('neural_primary_model_dir'),selection.get('neural_tta_d4',False))
        ge, _, _ = neural_vectors(gf, gm, 'identity',selection.get('neural_primary_model_dir'),selection.get('neural_tta_d4',False))
        query, gallery = np.stack([qe[idx].mean(0) for idx in sets]), np.stack([ge[idx].mean(0) for idx in groups])
        _, neural_sim = ranking(query, gallery, mode)
        neural_sim=standardize_similarity(neural_sim)
        secondary=selection.get('neural_secondary')
        if secondary and secondary['fraction']>0:
            qe2,_,mode2=neural_vectors(qf,qm,'identity',secondary['model_dir'],selection.get('neural_tta_d4',False))
            ge2,_,_=neural_vectors(gf,gm,'identity',secondary['model_dir'],selection.get('neural_tta_d4',False))
            query2=np.stack([qe2[idx].mean(0) for idx in sets])
            gallery2=np.stack([ge2[idx].mean(0) for idx in groups])
            _,sim2=ranking(query2,gallery2,mode2)
            fraction=secondary['fraction']
            neural_sim=(1-fraction)*neural_sim+fraction*standardize_similarity(sim2)
        sim = (1 - weight) * sim + weight * neural_sim
    order = np.argsort(-sim, axis=1)[:, :5]
    result = pd.DataFrame({'question_id': questions.question_id})
    for i in range(5):
        result[f'top_{i + 1}'] = np.array(names)[order[:, i]]
    return result


def main():
    parser = argparse.ArgumentParser(description='Generate both official 800-row competition submissions.')
    parser.add_argument('--test-dir', default='go_tests')
    parser.add_argument('--output-dir', default='outputs/go_submissions')
    parser.add_argument('--selection', default='outputs/go_competition_models/selection.json')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--rank-mode', choices=['unseen-player', 'known-player'], default='unseen-player')
    args = parser.parse_args()
    torch.set_num_threads(8)
    selection = json.loads(Path(args.selection).read_text())
    root, output = Path(args.test_dir), Path(args.output_dir)
    required = [root / f'{kind}_{split}.csv' for split in ['public', 'private'] for kind in
                ['rank_prediction_test', 'player_identification_test', 'player_identification_candidates']]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError('Missing official competition inputs: ' + ', '.join(missing))
    rank_rows, player_rows = [], []
    for split, prefix in [('public', 'pub_'), ('private', 'priv_')]:
        rq = pd.read_csv(root / f'rank_prediction_test_{split}.csv')
        iq = pd.read_csv(root / f'player_identification_test_{split}.csv')
        gallery = pd.read_csv(root / f'player_identification_candidates_{split}.csv')
        if len(rq) != 400 or len(iq) != 400:
            raise ValueError('Each public/private question file must have 400 questions.')
        if not rq.question_id.str.startswith(prefix).all() or not iq.question_id.str.startswith(prefix).all():
            raise ValueError('Question prefix does not match split.')
        counts = gallery.groupby('player_id').size()
        if len(counts) != 400 or not counts.eq(100).all():
            raise ValueError('Candidate pool must contain 400 players with 100 games each.')
        if not gallery.player_id.str.startswith(prefix + 'p_').all():
            raise ValueError('Candidate IDs belong to the wrong split.')
        print('Predicting', split, flush=True)
        rank_selection = selection['rank'] if args.rank_mode == 'unseen-player' else {'weights': {'known_player': 1.}, 'decision_rule': 'expected_score'}
        rank_rows.append(predict_rank(rq, rank_selection, args.workers, split))
        player_rows.append(predict_identity(iq, gallery, selection['identity'], args.workers))
    ranks, players = pd.concat(rank_rows, ignore_index=True), pd.concat(player_rows, ignore_index=True)
    assert len(ranks) == len(players) == 800
    assert not ranks.question_id.duplicated().any() and not players.question_id.duplicated().any()
    assert all(len(set(row)) == 5 for row in players.iloc[:, 1:].to_numpy())
    output.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(output / 'submission_rank.csv', index=False)
    players.to_csv(output / 'submission_player.csv', index=False)
    print('Wrote submission_rank.csv and submission_player.csv (800 rows each).', flush=True)


if __name__ == '__main__':
    main()
