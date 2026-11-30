from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from go_benchmark import CLASSES
from go_competition_protocol import load_cache, groups_for, episode, rank_decision, rank_metrics
from go_style_metric import means


def prototype_probability(query, gallery, labels, neighbors, temperature):
    distance = (query * query).sum(1)[:, None] + (gallery * gallery).sum(1)[None] - 2 * query @ gallery.T
    order = np.argsort(distance, axis=1)[:, :neighbors]
    selected = np.take_along_axis(distance, order, axis=1)
    weights = np.exp(-(selected - selected[:, :1]) / temperature)
    probability = np.zeros((len(query), 10), np.float32)
    for i in range(len(query)):
        probability[i] = np.bincount(labels[order[i]], weights=weights[i], minlength=10)
    return probability / probability.sum(1, keepdims=True)


def main():
    root = Path('outputs/go_rank_prototypes')
    root.mkdir(parents=True, exist_ok=True)
    df, features, _ = load_cache()
    groups = {p: idx for p, idx in groups_for(df, 0).items() if len(idx) >= 10}
    raw = means(features, list(groups.values()))
    labels = np.array([CLASSES.index(df.iloc[idx[0]]['rank']) for idx in groups.values()])
    fitted = np.load('outputs/go_style_metric/fisher_metric.npz')
    mean, scale, projection = fitted['mean'], fitted['scale'], fitted['projection']
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    vraw, traw = means(features, val['query']), means(features, test['query'])
    report = {'validation': {}, 'training_player_prototypes': len(groups)}
    best = -1
    for dim in [16, 32, 64, 128]:
        gallery = (raw - mean) / scale @ projection[:, :dim]
        query = (vraw - mean) / scale @ projection[:, :dim]
        for neighbors in [3, 7, 15, 31]:
            for temperature in [2., 8.]:
                probability = prototype_probability(query, gallery, labels, neighbors, temperature)
                score = rank_metrics(val['rank'], rank_decision(probability))
                key = f'dim{dim}_k{neighbors}_t{temperature}'
                report['validation'][key] = score
                if score['official_score'] > best:
                    best = score['official_score']
                    report['dimension'], report['neighbors'], report['temperature'] = dim, neighbors, temperature
                    np.savez(root / 'validation.npz', probability=probability)
        print('Prototype dimension', dim, 'best score', best, flush=True)
    dim = report['dimension']
    gallery = (raw - mean) / scale @ projection[:, :dim]
    query = (traw - mean) / scale @ projection[:, :dim]
    probability = prototype_probability(query, gallery, labels, report['neighbors'], report['temperature'])
    report['heldout_test'] = rank_metrics(test['rank'], rank_decision(probability))
    np.savez(root / 'model.npz', gallery=gallery, labels=labels, mean=mean, scale=scale, projection=projection[:, :dim])
    np.savez(root / 'test.npz', probability=probability)
    (root / 'results.json').write_text(json.dumps(report, indent=2))
    print('RANK PROTOTYPES HELDOUT', report['heldout_test'], flush=True)


if __name__ == '__main__':
    main()
