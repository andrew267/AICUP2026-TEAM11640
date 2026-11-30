"""Lossless shared feature cache; verified against the unmodified official parsers.

The cache stores boards after EVERY move (including pass), with the initial
empty board at position zero. Bit packing and zlib only change storage.
Rank tensors retain the tutorial's transpose and final-250-state convention.
Player tensors retain pre-move windows and skip passes exactly as upstream.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'official_baseline'))
from utils import SGFParseRankPrediction, SGFParsePlayerIdentification

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
MOVE_RE = re.compile(r';([BW])\[([a-s]{0,2})\]')


@njit(cache=True)
def group(board, point, seen, queue, stamp):
    seen[point] = stamp
    queue[0] = point
    end = 1
    head = 0
    alive = False
    while head < end:
        p = queue[head]
        head += 1
        for d in (-19, -1, 1, 19):
            n = p + d
            if n < 0 or n >= 361 or (d == -1 and p % 19 == 0) or (d == 1 and p % 19 == 18):
                continue
            if board[n] == 0:
                alive = True
            elif board[n] == board[p] and seen[n] != stamp:
                seen[n] = stamp
                queue[end] = n
                end += 1
    return end, alive


@njit(cache=True)
def replay(moves):
    board = np.zeros(361, np.uint8)
    states = np.zeros((len(moves) + 1, 361), np.uint8)
    seen = np.zeros(361, np.int32)
    queue = np.empty(361, np.int32)
    stamp = 0
    for i in range(len(moves)):
        c, p = moves[i]
        if p >= 0:
            if board[p]:
                raise ValueError('Occupied intersection')
            board[p] = c
            for d in (-19, -1, 1, 19):
                n = p + d
                if n < 0 or n >= 361 or (d == -1 and p % 19 == 0) or (d == 1 and p % 19 == 18):
                    continue
                if board[n] and board[n] != c:
                    stamp += 1
                    count, alive = group(board, n, seen, queue, stamp)
                    if not alive:
                        for k in range(count):
                            board[queue[k]] = 0
            stamp += 1
            count, alive = group(board, p, seen, queue, stamp)
            if not alive:
                for k in range(count):
                    board[queue[k]] = 0
        states[i + 1] = board
    return states.reshape((-1, 19, 19))


def encode(sgf):
    # Unsupported SGF constructs must not silently diverge from the reference.
    if any(t in sgf for t in ('AB[', 'AW[', 'AE[')) or sgf.count('(') != 1:
        raise ValueError('Setup stones / variations require reference fallback')
    found = MOVE_RE.findall(sgf)
    moves = np.array([(1 if c == 'B' else 2,
                       (18 - (ord(s[1])-97))*19 + ord(s[0])-97 if len(s) == 2 else -1)
                      for c, s in found], dtype=np.int32).reshape(-1, 2)
    states = replay(moves)
    planes = np.stack((states == 1, states == 2), axis=1).reshape(len(states), 2, 361)
    packed = np.packbits(planes, axis=-1)
    flags = np.array([c if p >= 0 else c+2 for c, p in moves], dtype=np.uint8)
    header = np.array([len(moves)], dtype='<u4').tobytes()
    return zlib.compress(header + flags.tobytes() + packed.tobytes(), 1)


def decode(record):
    raw = zlib.decompress(record)
    n = int(np.frombuffer(raw, '<u4', count=1)[0])
    flags = np.frombuffer(raw, np.uint8, count=n, offset=4)
    planes = np.frombuffer(raw, np.uint8, offset=4+n).reshape(n+1, 2, 46)
    return np.unpackbits(planes, axis=-1)[..., :361].reshape(n+1, 2, 19, 19), flags


def rank_features(boards, history=250):
    x = np.zeros((history, 2, 19, 19), np.uint8)
    selected = boards[-history:]
    x[-len(selected):] = selected.transpose(0, 1, 3, 2)
    return x.reshape(history*2, 19, 19)


def player_windows(boards, flags, color, which=None):
    valid = np.flatnonzero(flags <= 2)
    turns = np.flatnonzero(flags[valid] == (1 if color == 'B' else 2))
    turns = turns[turns >= 7]
    if which is not None:
        turns = turns[np.asarray(which)]
    indices = valid[turns[:, None] + np.arange(-7, 1)]
    own = 0 if color == 'B' else 1
    selected = boards[indices]
    color_plane = np.full((len(turns), 1, 19, 19), own == 0, np.uint8)
    return np.concatenate((selected[:, :, own], selected[:, :, 1-own], color_plane), axis=1)


def encode_batch(rows):
    return [encode(s) for s in rows]


def verify(data, count):
    rank = SGFParseRankPrediction()
    player = SGFParsePlayerIdentification()
    n = 0
    for _, row in data.sample(min(count, len(data)), random_state=712).iterrows():
        boards, flags = decode(encode(row.sgf_content))
        expected, error = rank.features_from_sgf_content(row.sgf_content)
        assert error is None
        np.testing.assert_array_equal(rank_features(boards), expected)
        expected = np.asarray(player.extract_features(row.sgf_content, row.color.lower()))
        np.testing.assert_array_equal(player_windows(boards, flags, row.color), expected)
        n += 1
    # Pass moves are handled differently by the two upstream parsers.
    for sgf in ['(;SZ[19];B[dd];W[pp];B[];W[cd];B[dc];W[cc];B[ee];W[ff];B[gg];W[];B[hh])']:
        b, f = decode(encode(sgf))
        np.testing.assert_array_equal(rank_features(b), rank.features_from_sgf_content(sgf)[0])
        for color in ['B', 'W']:
            expected = np.asarray(player.extract_features(sgf, color.lower()), dtype=np.uint8).reshape(-1, 17, 19, 19)
            np.testing.assert_array_equal(player_windows(b, f, color), expected)
    return dict(real_games_checked=n, rank='bit-exact', player_all_windows='bit-exact', pass_fixture='passed')


def build(data_dir, out, per_rank=0, workers=8):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ready = out / 'ready.json'
    if ready.exists():
        manifest = json.loads(ready.read_text())
        assert manifest['per_rank'] == per_rank
        return
    started = time.time()
    tables = []
    for level in LEVELS:
        df = pd.read_csv(Path(data_dir) / f'train_{level}.csv')
        df['source_row'] = np.arange(len(df))
        if per_rank:
            df = df.sample(n=min(per_rank, len(df)), random_state=42).sort_values('source_row')
        tables.append(df)
    data = pd.concat(tables, ignore_index=True)
    checks = verify(data, 100)
    print('Reference checks:', checks, flush=True)
    (out/'reference_checks.json').write_text(json.dumps(checks, indent=2))
    index = data.drop(columns='sgf_content').copy()
    # HD was added in v1.1 without changing moves; use the same canonical game
    # identity as the statistical cache so rebuilding from v1.1 preserves joins.
    index['sgf_hash'] = data.sgf_content.map(lambda s: hashlib.sha256(re.sub(r'HD\[\d+\]','',s).encode()).hexdigest())
    index.to_csv(out/'index.csv', index=False)
    dtype = np.dtype([('offset', '<u8'), ('length', '<u4')])
    offsets = np.lib.format.open_memmap(out/'offsets.npy', mode='w+', dtype=dtype, shape=(len(data),))
    # Per-rank transactions permit resuming without redoing completed ranks.
    done = 0
    replay(np.array([[1, 0]], dtype=np.int32))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for level, df in zip(LEVELS, tables):
            path = out/f'{level}.bin'
            checkpoint = out/f'{level}.done.json'
            if checkpoint.exists():
                records = json.loads(checkpoint.read_text())['offsets']
                for i, (off, length) in enumerate(records):
                    offsets[done+i] = (off, length)
                done += len(records)
                continue
            sgfs = df.sgf_content.tolist()
            jobs = [sgfs[i:i+200] for i in range(0, len(sgfs), 200)]
            records = []
            with path.open('wb') as stream:
                for batch in pool.map(encode_batch, jobs):
                    for value in batch:
                        offsets[done] = (stream.tell(), len(value))
                        records.append((stream.tell(), len(value)))
                        stream.write(value)
                        done += 1
                    if done % 10000 == 0 or done == len(data):
                        print(f'Features {done}/{len(data)} elapsed={(time.time()-started)/60:.1f} min', flush=True)
            checkpoint.write_text(json.dumps(dict(offsets=records)))
            offsets.flush()
    ready.write_text(json.dumps(dict(games=len(data), per_rank=per_rank, seconds=time.time()-started,
                                     reference_checks=checks, format='lossless zlib packed board histories'), indent=2))


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        if not (self.path/'ready.json').exists():
            raise ValueError('Cache is incomplete')
        self.df = pd.read_csv(self.path/'index.csv')
        self.offsets = np.load(self.path/'offsets.npy', mmap_mode='r')
        self.handles = {}

    def get(self, i):
        level = self.df['rank'].iat[int(i)]
        if level not in self.handles:
            self.handles[level] = (self.path/f'{level}.bin').open('rb')
        handle = self.handles[level]
        offset = self.offsets[int(i)]
        handle.seek(int(offset['offset']))
        return decode(handle.read(int(offset['length'])))

    def __getstate__(self):
        return {'path': self.path}

    def __setstate__(self, state):
        self.__init__(state['path'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=str(ROOT/'go_data/training'))
    p.add_argument('--out', required=True)
    p.add_argument('--per-rank', type=int, default=0)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    build(args.data, args.out, args.per_rank, args.workers)
