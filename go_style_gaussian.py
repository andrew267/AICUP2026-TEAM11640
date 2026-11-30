from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from go_competition_protocol import load_cache, episode, identity_metrics


def gaussian_similarity(gallery_vectors, query_means, sizes, shrinkage):
    centroid = gallery_vectors.mean(1)
    variance = gallery_vectors.var(1, ddof=1)
    variance = (1 - shrinkage) * variance + shrinkage * variance.mean(0, keepdims=True)
    variance = variance.clip(1e-5)
    similarity = np.empty((len(query_means), len(centroid)), np.float32)
    for i, query in enumerate(query_means):
        effective_n = 1 / (1 / sizes[i] + 1 / gallery_vectors.shape[1])
        similarity[i] = -.5 * (effective_n * ((query - centroid) ** 2 / variance).sum(1) + np.log(variance).sum(1))
    return similarity


def main():
    root = Path('outputs/go_style_gaussian')
    root.mkdir(parents=True, exist_ok=True)
    df, features, _ = load_cache()
    fitted = np.load('outputs/go_style_metric/fisher_metric.npz')
    projection, mean, scale = fitted['projection'][:, :64], fitted['mean'], fitted['scale']
    def vectors(e):
        g = (np.asarray(features[np.concatenate(e['gallery'])], np.float32) - mean) / scale @ projection
        q = (np.asarray(features[np.concatenate(e['query'])], np.float32) - mean) / scale @ projection
        ends = np.concatenate([[0], np.cumsum(e['sizes'])])
        qmean = np.stack([q[ends[i]:ends[i + 1]].mean(0) for i in range(400)])
        return g.reshape(400, 100, 64), qmean
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    vg, vq = vectors(val)
    report = {'dimension': 64, 'validation': {}}
    best = -1
    for shrink in [.25, .5, .75, 1.]:
        similarity = gaussian_similarity(vg, vq, val['sizes'], shrink)
        score = identity_metrics(np.argsort(-similarity, axis=1))
        report['validation'][str(shrink)] = score
        print('Gaussian shrink', shrink, score, flush=True)
        if score['official_score'] > best:
            best = score['official_score']
            report['shrinkage'] = shrink
            np.savez(root / 'validation.npz', similarity=similarity)
    tg, tq = vectors(test)
    similarity = gaussian_similarity(tg, tq, test['sizes'], report['shrinkage'])
    report['heldout_test'] = identity_metrics(np.argsort(-similarity, axis=1))
    np.savez(root / 'test.npz', similarity=similarity)
    (root / 'results.json').write_text(json.dumps(report, indent=2))
    print('GAUSSIAN HELDOUT', report['heldout_test'], flush=True)


if __name__ == '__main__':
    main()
