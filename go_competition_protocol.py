from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from go_benchmark import CLASSES


def load_cache(directory='outputs/go_recognition_cache'):
    root = Path(directory)
    if not (root / 'ready.json').exists():
        raise ValueError('Run go_recognition_features.py first; cache is not complete.')
    df = pd.read_csv(root / 'index.csv')
    return df, np.load(root / 'features.npy', mmap_mode='r'), np.load(root / 'maps.npy', mmap_mode='r')


def groups_for(df, partition):
    return {pid: np.asarray(idx, dtype=np.int64) for pid, idx in df[df.partition.eq(partition)].groupby('player_id').groups.items()}


def episode(df, partition, seed):
    rng = np.random.default_rng(seed)
    groups = groups_for(df, partition)
    if len(groups) != 400:
        raise ValueError(f'Expected 400 held-out players; got {len(groups)}')
    galleries, queries, sizes, names, ranks = [], [], [], [], []
    for pid, indices in sorted(groups.items()):
        shuffled = rng.permutation(indices)
        n = int(rng.integers(5, 21))
        if len(indices) < 100 + n:
            raise ValueError(f'Insufficient games for candidate {pid}')
        galleries.append(shuffled[:100])
        queries.append(shuffled[100:100 + n])
        sizes.append(n)
        names.append(pid)
        ranks.append(CLASSES.index(df.iloc[indices[0]]['rank']))
    assert not set(np.concatenate(galleries)) & set(np.concatenate(queries))
    return {'names': np.array(names), 'gallery': galleries, 'query': queries,
            'sizes': np.array(sizes), 'rank': np.array(ranks)}


def pooled_features(features, sets):
    result = np.empty((len(sets), features.shape[1] * 2), dtype=np.float32)
    for i, indices in enumerate(sets):
        values = np.asarray(features[indices], dtype=np.float32)
        result[i] = np.concatenate([values.mean(0), values.std(0, ddof=1) if len(indices) > 1 else np.zeros(values.shape[1])])
    return result


def rank_decision(probabilities):
    utility = probabilities.copy()
    utility[:, 1:] += np.exp(-1) * probabilities[:, :-1]
    utility[:, :-1] += np.exp(-1) * probabilities[:, 1:]
    return utility.argmax(1)


def rank_metrics(labels, predictions):
    distance = np.abs(labels - predictions)
    return {'official_score': float(np.mean(np.where(distance == 0, 1, np.where(distance == 1, np.exp(-1), 0)))),
            'accuracy': float(np.mean(distance == 0)), 'within_one': float(np.mean(distance <= 1))}


def identity_metrics(order):
    truth = np.arange(len(order))[:, None]
    hits = order[:, :5] == truth
    return {'official_score': float(np.mean((hits * np.exp(-np.arange(5))).sum(1))),
            'top1': float(hits[:, 0].mean()), 'top5': float(hits.any(1).mean())}


def save_episode(path, e):
    Path(path).write_text(json.dumps({'names': e['names'].tolist(), 'rank': e['rank'].tolist(),
                                     'gallery': [v.tolist() for v in e['gallery']],
                                     'query': [v.tolist() for v in e['query']]}, indent=2))
