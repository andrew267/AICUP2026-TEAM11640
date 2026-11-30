from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go_competition_protocol import load_cache, groups_for, episode, identity_metrics, save_episode


def means(features, sets):
    return np.stack([np.asarray(features[idx], np.float32).mean(0) for idx in sets])


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def ranking(query, gallery, metric):
    if metric == 'cosine':
        similarity = normalized(query) @ normalized(gallery).T
    else:
        similarity = 2 * query @ gallery.T - (gallery * gallery).sum(1)[None]
    return np.argsort(-similarity, axis=1), similarity


def fit_projection(df, features, out):
    file = out / 'fisher_metric.npz'
    if file.exists():
        a = np.load(file)
        return a['mean'], a['scale'], a['projection']
    rng = np.random.default_rng(83)
    groups = {p: idx for p, idx in groups_for(df, 0).items() if len(idx) >= 10}
    centroids = means(features, list(groups.values()))
    within = []
    for center, idx in zip(centroids, groups.values()):
        within.append(np.asarray(features[rng.choice(idx, min(16, len(idx)), replace=False)], np.float32) - center)
    within = np.concatenate(within)
    mean = centroids.mean(0)
    scale = np.sqrt(within.var(0) + centroids.var(0)).clip(.002)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(8)
    w = torch.from_numpy(within / scale).to(device)
    b = torch.from_numpy((centroids - mean) / scale).to(device)
    cw = (w.T @ w / len(w)).double()
    cb = (b.T @ b / len(b)).double()
    del w, b
    # Regularized Fisher metric: suppress variation between games of one player.
    ridge = .05 * cw.diagonal().mean()
    ew, vw = torch.linalg.eigh(cw + ridge * torch.eye(cw.shape[0], device=device))
    whitening = vw @ torch.diag(ew.clamp_min(1e-7).rsqrt())
    eb, vb = torch.linalg.eigh(whitening.T @ cb @ whitening)
    projection = (whitening @ vb[:, -512:].flip(1)).float().cpu().numpy()
    np.savez(file, mean=mean, scale=scale, projection=projection, eigenvalues=eb.cpu().numpy())
    print(f'Fisher metric fit on {len(groups)} training players and {len(within)} within-player residuals', flush=True)
    return mean, scale, projection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='outputs/go_recognition_cache')
    parser.add_argument('--output', default='outputs/go_style_metric')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df, features, _ = load_cache(args.cache)
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    save_episode(out / 'validation_episode.json', val)
    save_episode(out / 'test_episode.json', test)
    mean, scale, projection = fit_projection(df, features, out)
    vg, vq = means(features, val['gallery']), means(features, val['query'])
    report = {'protocol': '400 unseen players; 100 gallery games/player; 5-20 disjoint query games; official discounted top-5 scoring',
              'validation': {}}
    candidates = []
    for dimension in [0, 32, 64, 128, 256, 512]:
        gallery, query = (vg - mean) / scale, (vq - mean) / scale
        if dimension:
            gallery, query = gallery @ projection[:, :dimension], query @ projection[:, :dimension]
        for metric in ['cosine', 'euclidean']:
            order, _ = ranking(query, gallery, metric)
            scores = identity_metrics(order)
            name = f'fisher{dimension}_{metric}'
            report['validation'][name] = scores
            candidates.append((scores['official_score'], dimension, metric))
            print(name, scores, flush=True)
    _, dimension, metric = max(candidates)
    report['dimension'], report['metric'] = dimension, metric
    gallery = (means(features, test['gallery']) - mean) / scale
    query = (means(features, test['query']) - mean) / scale
    if dimension:
        gallery, query = gallery @ projection[:, :dimension], query @ projection[:, :dimension]
    order, similarity = ranking(query, gallery, metric)
    report['heldout_test'] = identity_metrics(order)
    np.savez(out / 'test_predictions.npz', order=order, similarity=similarity, names=test['names'])
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    print('STYLE HELDOUT', report['heldout_test'], flush=True)


if __name__ == '__main__':
    main()
