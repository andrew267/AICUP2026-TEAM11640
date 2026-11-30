from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from go_benchmark import CLASSES
from go_rank_predictor import parse_moves
from go_competition_protocol import load_cache, groups_for, episode, rank_decision, rank_metrics

PROFILES = ['11k', '8k', '5k', '2k', '1d', '2d', '3d', '4d', '5d', '6d']
GTP = 'ABCDEFGHJKLMNOPQRST'


def setup(root):
    root.mkdir(parents=True, exist_ok=True)
    downloads = {
        'katago.zip': 'https://github.com/lightvector/KataGo/releases/download/v1.18.1/katago-v1.18.1-opencl-windows-x64.zip',
        'b18c384nbt-humanv0.bin.gz': 'https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz'}
    provenance = []
    for name, url in downloads.items():
        target = root / name
        if not target.exists():
            print('Downloading', name, flush=True)
            response = requests.get(url, stream=True, timeout=120)
            response.raise_for_status()
            with target.open('wb') as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        provenance.append({'file': name, 'url': url, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    if not (root / 'engine' / 'katago.exe').exists():
        with zipfile.ZipFile(root / 'katago.zip') as archive:
            base = (root / 'engine').resolve()
            for name in archive.namelist():
                if not (base / name).resolve().is_relative_to(base):
                    raise ValueError('Archive path escapes engine directory.')
            archive.extractall(base)
    (root / 'source.json').write_text(json.dumps(provenance, indent=2))
    return (root / 'engine' / 'katago.exe').resolve(), (root / 'b18c384nbt-humanv0.bin.gz').resolve()


def run_engine(root, jobs, total, callback):
    executable, model = setup(root)
    config = root / 'analysis.cfg'
    log = (root / 'analysis.log').resolve().as_posix()
    config.write_text(f'logFile = {log}\nlogToStderr = true\nnumAnalysisThreads = 32\nnumSearchThreadsPerAnalysisThread = 1\n'
                      'nnMaxBatchSize = 32\nnnCacheSizePowerOfTwo = 17\nnnMutexPoolSizePowerOfTwo = 12\n'
                      'nnRandomize = false\nmaxVisits = 1\nignorePreRootHistory = false\nanalysisPVLen = 1\n')
    stderr = (root / 'stderr.log').open('w')
    process = subprocess.Popen([str(executable), 'analysis', '-model', str(model), '-config', str(config.resolve())],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True,
                               encoding='utf-8', bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    errors = []
    def writer():
        try:
            for query in jobs:
                process.stdin.write(json.dumps(query) + '\n')
            process.stdin.flush()
        except Exception as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    start = time.time()
    completed = 0
    try:
        while completed < total:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f'KataGo stopped ({process.poll()}); check {root / "stderr.log"}')
            response = json.loads(line)
            if 'error' in response:
                raise ValueError(f'KataGo query failed: {response}')
            if 'policy' not in response or response.get('isDuringSearch', False):
                continue
            callback(response)
            completed += 1
            if completed % 5000 == 0 or completed == total:
                print(f'Human policy {completed}/{total}, {completed / max(1, time.time() - start):.1f} positions/sec', flush=True)
    finally:
        process.terminate()
        process.wait(timeout=30)
        thread.join(timeout=5)
        stderr.close()
    if errors:
        raise RuntimeError(errors)


def construct_jobs(records, sets, samples, seed):
    rng = np.random.default_rng(seed)
    jobs, targets = [], {}
    for question, indices in enumerate(sets):
        chosen = indices[:min(6, len(indices))]
        per_game = max(1, samples // len(chosen))
        for game_no, idx in enumerate(chosen):
            sgf, color = records[int(idx)]
            moves = parse_moves(sgf)
            turns = [i for i, (c, x, y) in enumerate(moves) if c == color and x >= 0 and y >= 0 and 30 <= i <= 220]
            if not turns:
                continue
            selected = sorted(rng.choice(turns, min(per_game, len(turns)), replace=False).tolist())
            gtp_moves = [[c, 'pass' if x < 0 else f'{GTP[x]}{19-y}'] for c, x, y in moves[:max(selected)]]
            for p, profile in enumerate(PROFILES):
                identity = f'{question}_{game_no}_{p}'
                targets[identity] = {turn: moves[turn][2] * 19 + moves[turn][1] for turn in selected}
                jobs.append({'id': identity, 'moves': gtp_moves, 'rules': 'chinese', 'komi': 7.5,
                             'boardXSize': 19, 'boardYSize': 19, 'analyzeTurns': selected,
                             'includePolicy': True, 'maxVisits': 1,
                             'overrideSettings': {'humanSLProfile': 'rank_' + profile, 'ignorePreRootHistory': False}})
    return jobs, targets


def policy_features(root, records, sets, samples, name):
    file = root / f'{name}_{samples}.npz'
    if file.exists():
        return np.load(file)['features']
    jobs, targets = construct_jobs(records, sets, samples, 817)
    sums = np.zeros((len(sets), len(PROFILES), 4), np.float64)
    count = np.zeros((len(sets), len(PROFILES)), np.int64)
    total = sum(len(targets[j['id']]) for j in jobs)
    def callback(response):
        q, _, p = map(int, response['id'].split('_'))
        target = targets[response['id']][response['turnNumber']]
        raw_policy = np.array(response.get('humanPolicy', response['policy']))
        if raw_policy[target] < 0:
            raise ValueError(f'Observed move is illegal under analysis rules: {response["id"]}, turn {response["turnNumber"]}')
        policy = np.maximum(0, raw_policy)
        probability = max(1e-12, policy[target])
        sums[q, p] += [np.log(probability), float(policy.argmax() == target),
                       np.log1p((policy > policy[target]).sum()), -(policy * np.log(policy.clip(1e-12))).sum()]
        count[q, p] += 1
    run_engine(root / 'katago', jobs, total, callback)
    if (count == 0).any():
        raise ValueError('Some query sets have no policy samples.')
    values = sums / count[:, :, None]
    # Profile contrasts remove much of the common position difficulty.
    result = np.concatenate([values.reshape(len(sets), -1), (values[:, :, 0] - values[:, :1, 0])], axis=1).astype(np.float32)
    np.savez(file, features=result, counts=count)
    return result


def load_records(df, required):
    records = {}
    for rank in CLASSES:
        part = pd.read_csv(f'go_data/training/train_{rank}.csv')
        lookup = {(hashlib.sha256(row.sgf_content.encode()).hexdigest(), row.color): (row.sgf_content, row.color) for row in part.itertuples(index=False)}
        selected = df.iloc[required]
        for idx, row in selected[selected['rank'].eq(rank)].iterrows():
            records[int(idx)] = lookup[(row.sgf_hash, row.color)]
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/go_human_rank')
    parser.add_argument('--samples', type=int, default=24)
    parser.add_argument('--setup-only', action='store_true')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.setup_only:
        print(setup(out / 'katago'), flush=True)
        return
    df, _, _ = load_cache()
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    rng = np.random.default_rng(194)
    groups = groups_for(df, 0)
    training, labels = [], []
    for rank in CLASSES:
        candidates = [idx for idx in groups.values() if len(idx) >= 20 and df.iloc[idx[0]]['rank'] == rank]
        chosen = rng.choice(len(candidates), 40, replace=False)
        for index in chosen:
            idx = candidates[index]
            training.append(rng.choice(idx, int(rng.integers(5, 21)), replace=False))
            labels.append(CLASSES.index(rank))
    allsets = training + val['query'] + test['query']
    required = np.unique(np.concatenate(allsets))
    records = load_records(df, required)
    print('Human SL evaluation question sets:', len(allsets), 'SGFs:', len(records), flush=True)
    values = policy_features(out, records, allsets, args.samples, 'all_questions')
    x, xv, xt = values[:400], values[400:800], values[800:]
    labels = np.array(labels)
    report = {'profiles': PROFILES, 'samples_per_question': args.samples, 'validation': {},
              'external_model': 'KataGo b18c384nbt-humanv0, v1.15.0'}
    best_score = -1
    for c in [.01, .1, 1., 10.]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        model.fit(x, labels)
        vp = model.predict_proba(xv)
        score = rank_metrics(val['rank'], rank_decision(vp))
        report['validation'][str(c)] = score
        print('Human SL C=', c, score, flush=True)
        if score['official_score'] > best_score:
            best_score, best = score['official_score'], model
            report['selected_C'] = c
            np.savez(out / 'validation.npz', probability=vp)
    probability = best.predict_proba(xt)
    report['heldout_test'] = rank_metrics(test['rank'], rank_decision(probability))
    np.savez(out / 'test.npz', probability=probability)
    joblib.dump(best, out / 'calibration.joblib')
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    print('HUMAN SL HELDOUT', report['heldout_test'], flush=True)


if __name__ == '__main__':
    main()
