from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from go_competition_protocol import load_cache, episode, pooled_features, rank_decision, rank_metrics, identity_metrics
from go_style_metric import means, ranking


def standardize_similarity(s):
    return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True).clip(1e-7)


def main():
    output = Path('outputs/go_competition_models')
    output.mkdir(parents=True, exist_ok=True)
    df, features, _ = load_cache()
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    sources = {}
    xgb_dir = Path('outputs/go_rank_competition')
    if (xgb_dir / 'results.json').exists():
        model = XGBClassifier()
        model.load_model(xgb_dir / 'best_rank_xgb.json')
        model.set_params(device='cpu')
        sources['xgb'] = (model.predict_proba(pooled_features(features, val['query'])), model.predict_proba(pooled_features(features, test['query'])))
    for name, root, vfile, tfile in [('set_network', 'outputs/go_rank_set_network', 'validation.npz', 'test.npz'),
                                     ('neural', 'outputs/go_neural_recognition', 'best_rank_validation.npz', 'rank_test.npz'),
                                     ('human_sl', 'outputs/go_human_rank', 'validation.npz', 'test.npz'),
                                     ('prototypes', 'outputs/go_rank_prototypes', 'validation.npz', 'test.npz'),
                                     ('board', 'outputs/go_board_rank', 'validation.npz', 'test.npz')]:
        root = Path(root)
        if (root / 'results.json').exists():
            sources[name] = (np.load(root / vfile)['probability'], np.load(root / tfile)['probability'])
    if not sources:
        raise ValueError('No completed rank models.')
    configurations = [{name: 1.} for name in sources]
    names = list(sources)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            configurations.extend([{a: w, b: 1 - w} for w in [.25, .5, .75]])
    rank_report = {'validation': {}}
    best = -1
    for weights in configurations:
        probability = sum(w * sources[k][0] for k, w in weights.items())
        for rule in ['argmax', 'expected_score']:
            predictions = probability.argmax(1) if rule == 'argmax' else rank_decision(probability)
            score = rank_metrics(val['rank'], predictions)
            key = json.dumps(weights, sort_keys=True) + ':' + rule
            rank_report['validation'][key] = score
            if score['official_score'] > best:
                best = score['official_score']
                rank_report['weights'], rank_report['decision_rule'] = weights, rule
                rank_report['validation_selected'] = score
    probability = sum(w * sources[k][1] for k, w in rank_report['weights'].items())
    prediction = probability.argmax(1) if rank_report['decision_rule'] == 'argmax' else rank_decision(probability)
    rank_report['heldout_test'] = rank_metrics(test['rank'], prediction)
    np.savez(output / 'rank_test.npz', probability=probability, prediction=prediction, true_rank=test['rank'])
    style = Path('outputs/go_style_metric')
    sr = json.loads((style / 'results.json').read_text())
    metric = np.load(style / 'fisher_metric.npz')
    mean, scale = metric['mean'], metric['scale']
    dimension = sr['dimension']
    projection = metric['projection'][:, :dimension] if dimension else None
    def score_episode(e):
        g, q = (means(features, e['gallery']) - mean) / scale, (means(features, e['query']) - mean) / scale
        if projection is not None:
            g, q = g @ projection, q @ projection
        return ranking(q, g, sr['metric'])[1]
    fv, ft = score_episode(val), score_episode(test)
    identity_report = {'fisher_dimension': dimension, 'fisher_metric': sr['metric'], 'validation': {}}
    nv = np.load('outputs/go_neural_recognition/best_identity_validation.npz')['similarity']
    nt = np.load('outputs/go_neural_recognition/identity_test.npz')['similarity']
    best = -1
    bases = {'fisher': (fv, ft)}
    gaussian = Path('outputs/go_style_gaussian')
    if (gaussian / 'results.json').exists():
        bases['gaussian'] = (np.load(gaussian / 'validation.npz')['similarity'], np.load(gaussian / 'test.npz')['similarity'])
    for base, (v, t) in bases.items():
        for neural_weight in [0., .025, .05, .1, .25, .5, 1.]:
            sim = (1 - neural_weight) * standardize_similarity(v) + neural_weight * standardize_similarity(nv)
            order = np.argsort(-sim, axis=1)
            score = identity_metrics(order)
            identity_report['validation'][f'{base}_{neural_weight}'] = score
            if score['official_score'] > best:
                best = score['official_score']
                identity_report['neural_weight'] = neural_weight
                identity_report['base'] = base
                identity_report['validation_selected'] = score
    w = identity_report['neural_weight']
    sim = (1 - w) * standardize_similarity(bases[identity_report['base']][1]) + w * standardize_similarity(nt)
    identity_report['heldout_test'] = identity_metrics(np.argsort(-sim, axis=1))
    np.savez(output / 'identity_test.npz', similarity=sim, names=test['names'])
    report = {'rank': rank_report, 'identity': identity_report,
              'scope': 'Internal benchmark, not leaderboard: 400 held-out players; queries 5-20 games; candidate galleries 100 games/player. Model selection uses validation only.'}
    known_file = Path('outputs/go_known_player_rank/results.json')
    if known_file.exists():
        report['known_player_rank'] = json.loads(known_file.read_text())
    (output / 'selection.json').write_text(json.dumps(report, indent=2))
    print('SELECTED RANK', rank_report['weights'], rank_report['heldout_test'])
    print('SELECTED IDENTITY neural_weight=', w, identity_report['heldout_test'])


if __name__ == '__main__':
    main()
