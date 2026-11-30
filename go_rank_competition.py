from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from go_benchmark import CLASSES
from go_competition_protocol import load_cache, groups_for, episode, pooled_features, rank_decision, rank_metrics, save_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='outputs/go_recognition_cache')
    parser.add_argument('--output', default='outputs/go_rank_competition')
    parser.add_argument('--sets-per-player', type=int, default=16)
    parser.add_argument('--depths', type=int, nargs='+', default=[3, 5])
    parser.add_argument('--finish-saved', action='store_true')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df, features, _ = load_cache(args.cache)
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    save_episode(out / 'validation_episode.json', val)
    save_episode(out / 'test_episode.json', test)
    training_cache = out / 'training_sets.npz'
    if training_cache.exists():
        a = np.load(training_cache)
        x, y = a['x'], a['y']
    else:
        rng = np.random.default_rng(91)
        sets, y = [], []
        for pid, indices in groups_for(df, 0).items():
            if len(indices) < 5:
                continue
            label = CLASSES.index(df.iloc[indices[0]]['rank'])
            for _ in range(args.sets_per_player):
                n = min(len(indices), int(rng.integers(5, 21)))
                sets.append(rng.choice(indices, n, replace=False))
                y.append(label)
        x, y = pooled_features(features, sets), np.array(y)
        np.savez(training_cache, x=x, y=y)
    xv, xt = pooled_features(features, val['query']), pooled_features(features, test['query'])
    weights = len(y) / (10 * np.bincount(y))[y]
    print('Rank training question sets', x.shape, flush=True)
    report = {'protocol': '400 disjoint-player questions, 5-20 games each, 40 players per rank',
              'classes': CLASSES, 'validation': {}, 'training_sets': len(y)}
    best_score = -1
    if args.finish_saved:
        report = json.loads((out / 'progress.json').read_text())
        report['resumed_from_saved_model'] = True
        best = XGBClassifier()
        best.load_model(out / 'best_rank_xgb.json')
        best.set_params(device='cpu')
    for depth in ([] if args.finish_saved else args.depths):
        rate = .04 if depth <= 5 else .035
        model = XGBClassifier(n_estimators=2000, max_depth=depth, learning_rate=rate,
                              objective='multi:softprob', tree_method='hist', device='cuda',
                              eval_metric='mlogloss', early_stopping_rounds=100,
                              subsample=.85, colsample_bytree=.75, reg_lambda=12, min_child_weight=8,
                              n_jobs=12, random_state=42)
        model.fit(x, y, sample_weight=weights, eval_set=[(xv, val['rank'])], verbose=False)
        probability = model.predict_proba(xv)
        for rule in ['argmax', 'expected_score']:
            prediction = probability.argmax(1) if rule == 'argmax' else rank_decision(probability)
            scores = rank_metrics(val['rank'], prediction)
            name = f'xgb_depth{depth}_{rule}'
            report['validation'][name] = {**scores, 'best_iteration': model.best_iteration}
            print(name, scores, flush=True)
            if scores['official_score'] > best_score:
                best_score = scores['official_score']
                best = model
                report['selected_model'], report['decision_rule'] = name, rule
                model.save_model(out / 'best_rank_xgb.json')
        (out / 'progress.json').write_text(json.dumps(report, indent=2))
    probability = best.predict_proba(xt)
    prediction = probability.argmax(1) if report['decision_rule'] == 'argmax' else rank_decision(probability)
    report['heldout_test'] = rank_metrics(test['rank'], prediction)
    report['test_by_games'] = {f'{lo}-{hi}': rank_metrics(test['rank'][(test['sizes'] >= lo) & (test['sizes'] <= hi)], prediction[(test['sizes'] >= lo) & (test['sizes'] <= hi)]) for lo, hi in [(5, 9), (10, 14), (15, 20)]}
    pd.DataFrame({'player_id': test['names'], 'num_games': test['sizes'],
                  'true_rank': np.array(CLASSES)[test['rank']], 'pred_rank': np.array(CLASSES)[prediction]}).to_csv(out / 'heldout_predictions.csv', index=False)
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    print('RANK HELDOUT', report['heldout_test'], flush=True)


if __name__ == '__main__':
    main()
