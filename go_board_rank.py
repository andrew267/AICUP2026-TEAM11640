from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from go_benchmark import CLASSES
from go_competition_protocol import load_cache, groups_for, episode, rank_decision, rank_metrics
from go_neural_recognition import Residual


class BoardRankNet(nn.Module):
    def __init__(self, channels=64, blocks=6):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(128, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.GELU(),
                                     *[Residual(channels) for _ in range(blocks)], nn.Conv2d(channels, 8, 1), nn.GELU(), nn.Flatten())
        self.feature_net = nn.Sequential(nn.Linear(1376, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.2))
        self.head = nn.Sequential(nn.Linear(8 * 19 * 19 + 256, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(.3), nn.Linear(512, 10))

    def forward(self, board, features):
        x = torch.cat([(board == 1), (board == 2)], dim=1).to(features.dtype)
        return self.head(torch.cat([self.spatial(x), self.feature_net(features)], dim=1))


@torch.no_grad()
def board_probabilities(model, indices, history, features, mean, scale, device):
    model.eval()
    probabilities = []
    for start in range(0, len(indices), 128):
        idx = indices[start:start + 128]
        h = torch.from_numpy(np.asarray(history[idx])).to(device)
        f = torch.from_numpy(((np.asarray(features[idx], np.float32) - mean) / scale).clip(-8, 8)).to(device)
        with torch.amp.autocast(device_type=device, enabled=device == 'cuda'):
            logits = model(h, f)
        probabilities.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(probabilities)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--output', default='outputs/go_board_rank')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(909)
    rng = np.random.default_rng(909)
    df, features, _ = load_cache()
    history = np.load('outputs/go_recognition_cache/history.npy', mmap_mode='r')
    groups = {p: idx for p, idx in groups_for(df, 0).items() if len(idx) >= 8}
    indices = list(groups.values())
    ranks = np.array([CLASSES.index(df.iloc[idx[0]]['rank']) for idx in indices])
    by_rank = [np.flatnonzero(ranks == rank) for rank in range(10)]
    sampled = np.concatenate([idx[:20] for idx in indices])
    sample = np.asarray(features[sampled], np.float32)
    mean, scale = sample.mean(0), sample.std(0).clip(.005)
    np.savez(out / 'normalizer.npz', mean=mean, scale=scale)
    del sample
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = BoardRankNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * args.steps)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    history_scores, best, stale = [], -1, 0
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        total = 0
        for step in range(args.steps):
            selected = np.array([rng.choice(by_rank[c]) for c in range(10)])
            batch = np.concatenate([rng.choice(indices[p], 8, replace=False) for p in selected])
            h = torch.from_numpy(np.asarray(history[batch])).to(device)
            if rng.random() < .5:
                h = h.flip(-1)
            if rng.random() < .5:
                h = h.transpose(-1, -2)
            f = torch.from_numpy(((np.asarray(features[batch], np.float32) - mean) / scale).clip(-8, 8)).to(device)
            target = torch.arange(10, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=device == 'cuda'):
                logits = model(h, f)
                grouped_logits = logits.reshape(10, 8, 10).mean(1)
                loss = torch.nn.functional.cross_entropy(grouped_logits, target, label_smoothing=.03)
                loss = loss + .3 * torch.nn.functional.cross_entropy(logits, target.repeat_interleave(8), label_smoothing=.03)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        probabilities = board_probabilities(model, np.concatenate(val['query']), history, features, mean, scale, device)
        ends = np.concatenate([[0], np.cumsum(val['sizes'])])
        vp = np.stack([probabilities[ends[i]:ends[i + 1]].mean(0) for i in range(400)])
        score = rank_metrics(val['rank'], rank_decision(vp))
        history_scores.append({'epoch': epoch + 1, 'loss': total / args.steps, **score, 'seconds': time.time() - start})
        print('Board rank', history_scores[-1], flush=True)
        if score['official_score'] > best:
            best, stale = score['official_score'], 0
            torch.save({'state_dict': model.state_dict(), 'channels': 64, 'blocks': 6}, out / 'best_rank.pt')
            np.savez(out / 'validation.npz', probability=vp)
        else:
            stale += 1
        (out / 'history.json').write_text(json.dumps(history_scores, indent=2))
        if stale >= 4:
            break
    model.load_state_dict(torch.load(out / 'best_rank.pt', map_location=device, weights_only=True)['state_dict'])
    probabilities = board_probabilities(model, np.concatenate(test['query']), history, features, mean, scale, device)
    ends = np.concatenate([[0], np.cumsum(test['sizes'])])
    tp = np.stack([probabilities[ends[i]:ends[i + 1]].mean(0) for i in range(400)])
    report = {'validation_score': best, 'heldout_test': rank_metrics(test['rank'], rank_decision(tp)), 'epochs': len(history_scores)}
    np.savez(out / 'test.npz', probability=tp)
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    print('BOARD RANK HELDOUT', report, flush=True)


if __name__ == '__main__':
    main()
