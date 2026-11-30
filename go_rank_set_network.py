from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from go_competition_protocol import load_cache, episode, pooled_features, rank_decision, rank_metrics


class SetRankNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(.3),
                                     nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.2),
                                     nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 10))
        self.linear = nn.Linear(dim, 10)

    def forward(self, x):
        return self.network(x) + .1 * self.linear(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='outputs/go_recognition_cache')
    parser.add_argument('--training-sets', default='outputs/go_rank_competition/training_sets.npz')
    parser.add_argument('--output', default='outputs/go_rank_set_network')
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(885)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    df, features, _ = load_cache(args.cache)
    a = np.load(args.training_sets)
    x, y = a['x'], a['y']
    mean, scale = x.mean(0), x.std(0).clip(.003)
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    xv = (pooled_features(features, val['query']) - mean) / scale
    xt = (pooled_features(features, test['query']) - mean) / scale
    np.savez(out / 'normalizer.npz', mean=mean, scale=scale)
    x = torch.from_numpy(((x - mean) / scale).clip(-8, 8)).to(device)
    y = torch.from_numpy(y).to(device)
    xv = torch.from_numpy(xv.clip(-8, 8)).to(device)
    xt = torch.from_numpy(xt.clip(-8, 8)).to(device)
    model = SetRankNet(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    counts = torch.bincount(y)
    class_weights = len(y) / (10 * counts.float())
    best, stale, history = -1, 0, []
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(x), device=device)
        losses = []
        for batch in permutation.split(1024):
            logits = model(x[batch])
            ce = torch.nn.functional.cross_entropy(logits, y[batch], weight=class_weights, label_smoothing=.02)
            target = torch.nn.functional.one_hot(y[batch], 10).float()
            ordinal = (logits.softmax(1).cumsum(1) - target.cumsum(1)).square().mean()
            loss = ce + .5 * ordinal
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        model.eval()
        with torch.no_grad():
            vp = model(xv).softmax(1).cpu().numpy()
        score = rank_metrics(val['rank'], rank_decision(vp))
        history.append({'epoch': epoch + 1, 'loss': float(np.mean(losses)), **score})
        print('Set rank', history[-1], flush=True)
        if score['official_score'] > best:
            best, stale = score['official_score'], 0
            torch.save({'dim': x.shape[1], 'state_dict': model.state_dict()}, out / 'best_rank.pt')
            np.savez(out / 'validation.npz', probability=vp)
        else:
            stale += 1
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        if stale >= 10:
            break
    ckpt = torch.load(out / 'best_rank.pt', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    with torch.no_grad():
        tp = model(xt).softmax(1).cpu().numpy()
    np.savez(out / 'test.npz', probability=tp)
    report = {'validation_score': best, 'heldout_test': rank_metrics(test['rank'], rank_decision(tp)), 'epochs': len(history)}
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    print('SET RANK HELDOUT', report, flush=True)


if __name__ == '__main__':
    main()
