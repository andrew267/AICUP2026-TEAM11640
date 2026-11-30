from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from go_benchmark import CLASSES
from go_rank_predictor import parse_moves

FEATURE_DIM = 1376


@njit(cache=True)
def neighbors(position):
    x, y = position % 19, position // 19
    result = np.full(4, -1, np.int32)
    if x > 0:
        result[0] = position - 1
    if x < 18:
        result[1] = position + 1
    if y > 0:
        result[2] = position - 19
    if y < 18:
        result[3] = position + 19
    return result


@njit(cache=True)
def group(board, position, seen, libseen, queue, stamp):
    color = board[position]
    seen[position] = stamp
    queue[0] = position
    end, current, liberties = 1, 0, 0
    while current < end:
        p = queue[current]
        current += 1
        for nb in neighbors(p):
            if nb < 0:
                continue
            if board[nb] == 0:
                if libseen[nb] != stamp:
                    libseen[nb] = stamp
                    liberties += 1
            elif board[nb] == color and seen[nb] != stamp:
                seen[nb] = stamp
                queue[end] = nb
                end += 1
    return end, liberties


@njit(cache=True)
def canonical_pattern(board, x, y, color):
    best = 999999
    for swap in range(2):
        for sx in (-1, 1):
            for sy in (-1, 1):
                code = 0
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        xx = x + sx * (dy if swap else dx)
                        yy = y + sy * (dx if swap else dy)
                        v = 3
                        if 0 <= xx < 19 and 0 <= yy < 19:
                            stone = board[yy * 19 + xx]
                            v = 0 if stone == 0 else 1 if stone == color else 2
                        code = code * 4 + v
                best = min(best, code)
    return best % 64


@njit(cache=True)
def bin_value(value, boundaries):
    for i in range(len(boundaries)):
        if value <= boundaries[i]:
            return i
    return len(boundaries)


@njit(cache=True)
def extract_arrays(moves, player):
    board = np.zeros(361, np.int8)
    seen = np.zeros(361, np.int32)
    libseen = np.zeros(361, np.int32)
    queue = np.empty(361, np.int32)
    features = np.zeros(FEATURE_DIM, np.float32)
    maps = np.zeros((8, 19, 19), np.uint8)
    counts = np.zeros(8, np.int32)
    heatcounts = np.zeros(3, np.int32)
    previous = np.full(2, -1, np.int32)
    previous_color = np.full((3, 2), -1, np.int32)
    stamp, passes, invalid, owncount = 0, 0, 0, 0
    features[1212:] = -1
    for i in range(len(moves)):
        color, x, y = moves[i]
        own = color == player
        owncount += int(own)
        if x < 0 or y < 0:
            passes += 1
            continue
        p = y * 19 + x
        if board[p] != 0:
            invalid += 1
            continue
        phase = 0 if i < 30 else 1 if i < 80 else 2 if i < 160 else 3
        channel = phase * 2 + int(not own)
        offset = channel * 114
        counts[channel] += 1
        if maps[channel, y, x] < 255:
            maps[channel, y, x] += 1
        edge = min(x, y, 18 - x, 18 - y)
        features[offset + edge] += 1
        pattern = canonical_pattern(board, x, y, color)
        features[offset + 50 + pattern] += 1
        jump_sq = 0
        if previous[0] >= 0:
            jump_sq = (x - previous[0]) ** 2 + (y - previous[1]) ** 2
        ownjump_sq = 0
        if previous_color[color, 0] >= 0:
            ownjump_sq = (x - previous_color[color, 0]) ** 2 + (y - previous_color[color, 1]) ** 2
        bounds = np.array([0., 1., 4., 9., 25., 64., 144.])
        features[offset + 34 + bin_value(jump_sq, bounds)] += 1
        features[offset + 42 + bin_value(ownjump_sq, bounds)] += 1
        board[p] = color
        captured = 0
        for nb in neighbors(p):
            if nb >= 0 and board[nb] == 3 - color:
                stamp += 1
                size, liberties = group(board, nb, seen, libseen, queue, stamp)
                if liberties == 0:
                    for k in range(size):
                        board[queue[k]] = 0
                    captured += size
        stamp += 1
        size, liberties = group(board, p, seen, libseen, queue, stamp)
        if liberties == 0:
            invalid += 1
            for k in range(size):
                board[queue[k]] = 0
        features[offset + 10 + min(liberties, 9)] += 1
        features[offset + 20 + bin_value(size, np.array([1., 2., 3., 5., 8., 13., 21.]))] += 1
        features[offset + 28 + bin_value(captured, np.array([0., 1., 2., 4., 8.]))] += 1
        if own:
            hp = 0 if i < 80 else 1 if i < 160 else 2
            a, b = min(x, 18 - x), min(y, 18 - y)
            a, b = min(a, b), max(a, b)
            features[912 + hp * 100 + a * 10 + b] += 1
            heatcounts[hp] += 1
        if i < 40:
            a, b = min(x, 18 - x), min(y, 18 - y)
            features[1212 + i * 4] = min(a, b) / 9
            features[1213 + i * 4] = max(a, b) / 9
            features[1214 + i * 4] = 1.0 if own else 0.0
            features[1215 + i * 4] = np.sqrt(jump_sq) / 26
        previous[0], previous[1] = x, y
        previous_color[color, 0], previous_color[color, 1] = x, y
    for ch in range(8):
        features[ch * 114:(ch + 1) * 114] /= max(1, counts[ch])
    for hp in range(3):
        features[912 + hp * 100:912 + (hp + 1) * 100] /= max(1, heatcounts[hp])
    features[1372] = len(moves) / 400
    features[1373] = 1.0 if player == 1 else 0.0
    features[1374] = passes / max(1, len(moves))
    features[1375] = owncount / max(1, len(moves))
    return features, maps, board, invalid


def extract(sgf, color):
    parsed = parse_moves(sgf)
    moves = np.array([(1 if c == 'B' else 2, x, y) for c, x, y in parsed], np.int32).reshape(-1, 3)
    return extract_arrays(moves, 1 if str(color).upper() == 'B' else 2)


def batch_extract(rows):
    values = [extract(s, c) for s, c in rows]
    return np.stack([v[0] for v in values]), np.stack([v[1] for v in values]), sum(v[3] for v in values)


def verify():
    from sgfmill import boards
    count = 0
    rng = np.random.default_rng(53)
    for rank in CLASSES:
        df = pd.read_csv(f'go_data/training/train_{rank}.csv')
        for row in df.sample(10, random_state=int(rng.integers(100000))).itertuples(index=False):
            reference = boards.Board(19)
            for color, x, y in parse_moves(row.sgf_content):
                if x >= 0 and y >= 0:
                    reference.play(18 - y, x, color.lower())
            expected = np.array([0 if reference.get(18 - y, x) is None else 1 if reference.get(18 - y, x) == 'b' else 2 for y in range(19) for x in range(19)])
            _, _, actual, invalid = extract(row.sgf_content, row.color)
            np.testing.assert_array_equal(actual, expected)
            assert invalid == 0
            count += 1
    print(f'Capture replay agrees with sgfmill on {count} real games across all ranks.', flush=True)


def prepare(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'ready.json').exists():
        print('Feature cache already complete.', flush=True)
        return
    extract('(;SZ[19];B[dd];W[pq])', 'B')
    frames = [pd.read_csv(Path(args.data) / f'train_{c}.csv') for c in CLASSES]
    df = pd.concat(frames, ignore_index=True)
    del frames
    # v1.1 only adds HD metadata; use the same game identity as the audited v1.0 cache.
    df['sgf_hash'] = df.sgf_content.map(lambda s: hashlib.sha256(re.sub(r'HD\[\d+\]','',s).encode()).hexdigest())
    df = df.drop_duplicates(['player_id', 'sgf_hash']).reset_index(drop=True)
    players = df.groupby('player_id').agg(rank=('rank', 'first'), games=('rank', 'size'))
    players['partition'] = 0
    rng = np.random.default_rng(20261013)
    for rank in CLASSES:
        ids = players[(players['rank'] == rank) & (players.games >= 120)].index.to_numpy()
        assert len(ids) >= 80, f'Insufficient high-volume players in {rank}'
        rng.shuffle(ids)
        players.loc[ids[:40], 'partition'] = 1
        players.loc[ids[40:80], 'partition'] = 2
    df['partition'] = df.player_id.map(players.partition)
    priority = df.groupby('sgf_hash').partition.transform('max')
    df = df[df.partition.eq(priority)].reset_index(drop=True)
    assert df.groupby('sgf_hash').partition.nunique().eq(1).all()
    metadata = df.drop(columns='sgf_content')
    metadata.to_csv(out / 'index.csv', index=False)
    players.to_csv(out / 'players.csv')
    f = np.lib.format.open_memmap(out / 'features.npy', mode='w+', dtype=np.float16, shape=(len(df), FEATURE_DIM))
    maps = np.lib.format.open_memmap(out / 'maps.npy', mode='w+', dtype=np.uint8, shape=(len(df), 8, 19, 19))
    jobs = list(zip(df.sgf_content, df.color))
    batches = [jobs[i:i + 250] for i in range(0, len(jobs), 250)]
    invalid = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (fb, mb, bad) in enumerate(pool.map(batch_extract, batches)):
            start = i * 250
            f[start:start + len(fb)] = fb
            maps[start:start + len(mb)] = mb
            invalid += bad
            if (i + 1) % 200 == 0:
                print(f'Features {min(start + len(fb), len(df))}/{len(df)}; invalid moves={invalid}', flush=True)
    f.flush()
    maps.flush()
    if invalid:
        raise ValueError(f'Found {invalid} invalid moves; inspect before using cache.')
    (out / 'ready.json').write_text(json.dumps({'games': len(df), 'features': FEATURE_DIM,
                                              'validation_players': 400, 'test_players': 400,
                                              'seed': 20261013, 'invalid_moves': invalid}, indent=2))
    print('Full recognition feature cache complete.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='go_data/training')
    parser.add_argument('--output', default='outputs/go_recognition_cache')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        prepare(args)
