from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from go_rank_predictor import parse_moves

CLASSES = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
SEQ_LEN = 260


def official_timesnet(root: Path):
    vendor = root / 'vendor' / 'Time-Series-Library'
    manifest = vendor / 'source.json'
    if not manifest.exists():
        response = requests.get('https://api.github.com/repos/thuml/Time-Series-Library/commits/main', timeout=60)
        response.raise_for_status()
        commit = response.json()['sha']
        files = ['models/TimesNet.py', 'layers/Embed.py', 'layers/Conv_Blocks.py', 'LICENSE']
        for name in files:
            response = requests.get(f'https://raw.githubusercontent.com/thuml/Time-Series-Library/{commit}/{name}', timeout=60)
            response.raise_for_status()
            target = vendor / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(response.content)
        manifest.write_text(json.dumps({'repository': 'https://github.com/thuml/Time-Series-Library', 'commit': commit, 'files': files}, indent=2))
    sys.path.insert(0, str(vendor.resolve()))
    return importlib.import_module('models.TimesNet').Model


def encode(sgf, color):
    moves = parse_moves(sgf)
    sequence = np.zeros((SEQ_LEN, 10), dtype=np.float32)
    masks = np.zeros(SEQ_LEN, dtype=np.float32)
    summaries = [len(moves), float(color == 'B')]
    coords = np.array([(x, y) for _, x, y in moves], dtype=np.float32).reshape(-1, 2)
    own = np.array([c == color for c, _, _ in moves])
    valid = (coords >= 0).all(axis=1)
    edge = np.minimum(coords, 18 - coords).min(axis=1)
    corner = np.linalg.norm(np.minimum(coords, 18 - coords), axis=1)
    delta = np.zeros_like(coords)
    delta[1:] = coords[1:] - coords[:-1]
    jump = np.linalg.norm(delta, axis=1)
    ownjump = np.zeros(len(moves), dtype=np.float32)
    ownjump[2:] = np.linalg.norm(coords[2:] - coords[:-2], axis=1)
    n = min(SEQ_LEN, len(moves))
    if n:
        sequence[:n] = np.column_stack((coords[:n] / 18, own[:n], valid[:n], edge[:n] / 9,
                                       corner[:n] / 13, np.abs(delta[:n]) / 18,
                                       jump[:n] / 26, ownjump[:n] / 26))
        masks[:n] = 1
    for start, stop in [(0, 30), (30, 60), (60, 120), (120, 180), (180, 260), (260, 10000), (0, 10000)]:
        phase = (np.arange(len(moves)) >= start) & (np.arange(len(moves)) < stop)
        for who in (own, ~own):
            selected = phase & who & valid
            summaries.extend([selected.sum(), (phase & who & ~valid).sum()])
            for values in (edge, corner, jump, ownjump):
                a = values[selected]
                summaries.extend([a.mean(), a.std(), *np.quantile(a, [.1, .5, .9])] if a.size else [0] * 5)
            hist = np.bincount(edge[selected].astype(int), minlength=10) / max(1, selected.sum())
            summaries.extend(hist)
            summaries.extend([(jump[selected] <= d).mean() if selected.any() else 0 for d in (1, 2, 3, 5, 10)])
    # Opening coordinates are folded under board symmetries; IDs never enter features.
    opening = np.full((40, 4), -1, dtype=np.float32)
    for i in range(min(40, len(moves))):
        if valid[i]:
            opening[i] = [*np.sort(np.minimum(coords[i], 18 - coords[i])) / 9, own[i], jump[i] / 26]
    summaries.extend(opening.ravel())
    return np.array(summaries, dtype=np.float32), sequence, masks


def encode_batch(rows):
    encoded = [encode(sgf, color) for sgf, color in rows]
    return tuple(np.stack([r[i] for r in encoded]) for i in range(3))


def prepare(args, out):
    cache = out / f'features_{args.per_class}_{args.seed}.npz'
    meta = cache.with_suffix('.csv')
    if cache.exists() and meta.exists():
        a = np.load(cache)
        return pd.read_csv(meta), a['features'], a['sequences'], a['masks']
    frames = []
    for rank in CLASSES:
        frame = pd.read_csv(Path(args.data) / f'train_{rank}.csv')
        if not frame['rank'].eq(rank).all():
            raise ValueError(f'Unexpected rank in train_{rank}.csv')
        frames.append(frame.sample(min(args.per_class, len(frame)), random_state=args.seed))
    df = pd.concat(frames, ignore_index=True)
    df['sgf_hash'] = df.sgf_content.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    df = df.drop_duplicates(['player_id', 'sgf_hash']).reset_index(drop=True)
    features, sequences, masks = [], [], []
    rows = list(zip(df.sgf_content, df.color))
    batches = [rows[i:i + 250] for i in range(0, len(rows), 250)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (f, s, m) in enumerate(pool.map(encode_batch, batches)):
            features.append(f)
            sequences.append(s)
            masks.append(m)
            if (i + 1) % 40 == 0:
                print(f'Encoded {min((i + 1) * 250, len(df))}/{len(df)}', flush=True)
    arrays = [np.concatenate(v) for v in (features, sequences, masks)]
    np.savez(cache, features=arrays[0], sequences=arrays[1], masks=arrays[2])
    df.drop(columns='sgf_content').to_csv(meta, index=False)
    return df.drop(columns='sgf_content'), *arrays


def split_data(df, y, seed):
    df = df.assign(game_key=df['rank'].astype(str) + ':' + df.game_id.astype(str))
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    trainval, test = next(splitter.split(df, y, df.player_id))
    inner = StratifiedGroupKFold(5, shuffle=True, random_state=seed + 1)
    train, val = next(inner.split(df.iloc[trainval], y[trainval], df.iloc[trainval].player_id))
    train, val = trainval[train], trainval[val]
    # A game may be represented by both players; also remove games across partitions.
    def remove_overlap(indices, held):
        return indices[~df.iloc[indices].sgf_hash.isin(set(df.iloc[held].sgf_hash)).to_numpy()
                       & ~df.iloc[indices].game_key.isin(set(df.iloc[held].game_key)).to_numpy()]
    val = remove_overlap(val, test)
    train = remove_overlap(train, np.concatenate([val, test]))
    for a, b in [(train, val), (train, test), (val, test)]:
        for col in ['player_id', 'game_key', 'sgf_hash']:
            assert not set(df.iloc[a][col]) & set(df.iloc[b][col]), col
    for indices in (train, val, test):
        assert len(np.unique(y[indices])) == len(CLASSES)
    return train, val, test


def metrics(y, proba):
    return {'accuracy': float(accuracy_score(y, proba.argmax(1))),
            'macro_f1': float(f1_score(y, proba.argmax(1), average='macro')),
            'log_loss': float(log_loss(y, proba, labels=np.arange(len(CLASSES))))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='go_data/training')
    parser.add_argument('--output', default='outputs/go_benchmark')
    parser.add_argument('--per-class', type=int, default=5000)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--models', choices=['both', 'xgb', 'timesnet'], default='both')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df, features, sequences, masks = prepare(args, out)
    y = df['rank'].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    tr, va, te = split_data(df, y, args.seed)
    split = np.full(len(df), 'excluded', dtype=object)
    for name, idx in [('train', tr), ('validation', va), ('test', te)]:
        split[idx] = name
    df.assign(split=split).to_csv(out / 'split.csv', index=False)
    print(f'Splits train={len(tr)}, validation={len(va)}, test={len(te)}; features={features.shape[1]}', flush=True)
    report = {'args': vars(args), 'classes': CLASSES, 'split_sizes': [len(tr), len(va), len(te)], 'validation': {}}
    predictions = {}
    if args.models in ['both', 'xgb']:
        best_score = -1
        for depth, rate in [(4, .06), (6, .05), (8, .04)]:
            start = time.time()
            model = XGBClassifier(n_estimators=1600, max_depth=depth, learning_rate=rate,
                                  objective='multi:softprob', eval_metric='mlogloss', tree_method='hist',
                                  device='cuda', subsample=.85, colsample_bytree=.85, reg_lambda=8,
                                  min_child_weight=8, early_stopping_rounds=70, random_state=args.seed, n_jobs=12)
            model.fit(features[tr], y[tr], eval_set=[(features[va], y[va])], verbose=False)
            vp = model.predict_proba(features[va])
            score = metrics(y[va], vp)
            name = f'xgb_depth{depth}'
            report['validation'][name] = {**score, 'best_iteration': model.best_iteration, 'seconds': time.time() - start}
            print(name, report['validation'][name], flush=True)
            model.save_model(out / f'{name}.json')
            (out / 'progress.json').write_text(json.dumps(report, indent=2))
            if score['accuracy'] > best_score:
                best_score = score['accuracy']
                best_xgb = model
                best_name = name
                predictions['xgb_val'] = vp
        predictions['xgb_test'] = best_xgb.predict_proba(features[te])
        best_xgb.save_model(out / 'best_xgb.json')
        report['best_xgb'] = best_name
    if args.models in ['both', 'timesnet']:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        torch.set_num_threads(8)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        config = dict(task_name='classification', seq_len=SEQ_LEN, label_len=0, pred_len=0, top_k=2,
                      d_model=32, d_ff=64, num_kernels=3, e_layers=2, enc_in=10,
                      embed='timeF', freq='h', dropout=.2, num_class=len(CLASSES))
        model = official_timesnet(Path('.'))(SimpleNamespace(**config)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        dataset = TensorDataset(torch.from_numpy(sequences[tr]), torch.from_numpy(masks[tr]), torch.from_numpy(y[tr]))
        loader = DataLoader(dataset, batch_size=128, shuffle=True, pin_memory=device == 'cuda')
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=.05)

        @torch.no_grad()
        def predict(indices):
            model.eval()
            outputs = []
            for start in range(0, len(indices), 128):
                idx = indices[start:start + 128]
                logits = model(torch.from_numpy(sequences[idx]).to(device), torch.from_numpy(masks[idx]).to(device), None, None)
                outputs.append(logits.softmax(-1).cpu().numpy())
            return np.concatenate(outputs)

        best_score, stale = -1, 0
        history = []
        for epoch in range(args.epochs):
            start = time.time()
            model.train()
            total = 0
            for xb, mb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb.to(device), mb.to(device), None, None)
                loss = loss_fn(logits, yb.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                total += loss.item() * len(xb)
            scheduler.step()
            vp = predict(va)
            scores = metrics(y[va], vp)
            history.append({'epoch': epoch + 1, 'train_loss': total / len(tr), **scores, 'seconds': time.time() - start})
            print('TimesNet', history[-1], flush=True)
            if scores['accuracy'] > best_score:
                best_score, stale = scores['accuracy'], 0
                torch.save({'config': config, 'state_dict': model.state_dict(), 'classes': CLASSES}, out / 'best_timesnet.pt')
                predictions['timesnet_val'] = vp
                report['validation']['timesnet'] = {**scores, 'epoch': epoch + 1}
            else:
                stale += 1
            (out / 'timesnet_history.json').write_text(json.dumps(history, indent=2))
            if stale >= 5:
                break
        checkpoint = torch.load(out / 'best_timesnet.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        predictions['timesnet_test'] = predict(te)
    candidates = {k.removesuffix('_val'): v for k, v in predictions.items() if k.endswith('_val')}
    if len(candidates) == 2:
        for weight in [.25, .5, .75]:
            name = f'ensemble_xgb_{weight}'
            candidates[name] = weight * predictions['xgb_val'] + (1 - weight) * predictions['timesnet_val']
            predictions[name + '_test'] = weight * predictions['xgb_test'] + (1 - weight) * predictions['timesnet_test']
            report['validation'][name] = metrics(y[va], candidates[name])
    winner = max(candidates, key=lambda k: accuracy_score(y[va], candidates[k].argmax(1)))
    report['selected_model'] = winner
    # The held-out test is evaluated only after model selection on validation.
    test_proba = predictions[winner + '_test']
    report['heldout_test'] = metrics(y[te], test_proba)
    report['classification_report'] = classification_report(y[te], test_proba.argmax(1), target_names=CLASSES, output_dict=True)
    np.savez(out / 'predictions.npz', **predictions, y_validation=y[va], y_test=y[te])
    pd.DataFrame({'player_id': df.iloc[te].player_id, 'game_id': df.iloc[te].game_id,
                  'true_rank': np.array(CLASSES)[y[te]], 'pred_rank': np.array(CLASSES)[test_proba.argmax(1)]}).to_csv(out / 'heldout_predictions.csv', index=False)
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    print('SELECTED', winner, 'HELDOUT TEST', report['heldout_test'], flush=True)


if __name__ == '__main__':
    main()
