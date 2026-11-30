from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from go_benchmark import CLASSES
from go_recognition_features import group, neighbors
from go_rank_predictor import parse_moves

HISTORY = 64


@njit(cache=True)
def replay_history(moves, player):
    board = np.zeros(361, np.int8)
    seen, libseen = np.zeros(361, np.int32), np.zeros(361, np.int32)
    queue = np.empty(361, np.int32)
    output = np.zeros((HISTORY, 19, 19), np.uint8)
    # Sample the last 256 plies at four-ply intervals, including the final state.
    turns = np.arange(HISTORY) * 4 + len(moves) - HISTORY * 4 + 3
    stamp, invalid = 0, 0
    slot = 0
    while slot < HISTORY and turns[slot] < 0:
        slot += 1
    for i in range(len(moves)):
        color, x, y = moves[i]
        if x >= 0 and y >= 0:
            p = y * 19 + x
            if board[p] != 0:
                invalid += 1
            else:
                board[p] = color
                for nb in neighbors(p):
                    if nb >= 0 and board[nb] == 3 - color:
                        stamp += 1
                        size, liberties = group(board, nb, seen, libseen, queue, stamp)
                        if liberties == 0:
                            for j in range(size):
                                board[queue[j]] = 0
                stamp += 1
                size, liberties = group(board, p, seen, libseen, queue, stamp)
                if liberties == 0:
                    invalid += 1
                    for j in range(size):
                        board[queue[j]] = 0
        if slot < HISTORY and i == turns[slot]:
            for p in range(361):
                output[slot, p // 19, p % 19] = 0 if board[p] == 0 else 1 if board[p] == player else 2
            slot += 1
    return output, invalid


def extract_history(sgf, color):
    moves = np.array([(1 if c == 'B' else 2, x, y) for c, x, y in parse_moves(sgf)], np.int32).reshape(-1, 3)
    return replay_history(moves, 1 if color == 'B' else 2)


def history_batch(rows):
    values = [extract_history(s, c) for s, c in rows]
    return np.stack([v[0] for v in values]), sum(v[1] for v in values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    root = Path('outputs/go_recognition_cache')
    if (root / 'history_ready.json').exists():
        print('Board history cache complete already.')
        return
    metadata = pd.read_csv(root / 'index.csv')
    if len(metadata) != 1000000:
        raise ValueError('History builder expects original full release row layout.')
    extract_history('(;SZ[19];B[dd];W[pp])', 'B')
    histories = np.lib.format.open_memmap(root / 'history.npy', mode='w+', dtype=np.uint8,
                                         shape=(len(metadata), HISTORY, 19, 19))
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rank in CLASSES:
            df = pd.read_csv(f'go_data/training/train_{rank}.csv')
            expected = metadata.iloc[done:done + len(df)]
            for col in ['player_id', 'game_id', 'color', 'rank']:
                assert np.array_equal(expected[col].to_numpy(), df[col].to_numpy()), col
            rows = list(zip(df.sgf_content, df.color))
            batches = [rows[i:i + 250] for i in range(0, len(rows), 250)]
            for batch, invalid in pool.map(history_batch, batches):
                if invalid:
                    raise ValueError('Invalid capture replay in history cache.')
                histories[done:done + len(batch)] = batch
                done += len(batch)
                if done % 100000 == 0:
                    print(f'Board history {done}/{len(metadata)}', flush=True)
    histories.flush()
    (root / 'history_ready.json').write_text(json.dumps({'games': done, 'states': HISTORY, 'invalid_moves': 0}, indent=2))
    print('Board history extraction complete.', flush=True)


if __name__ == '__main__':
    main()
