from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from pytorch_metric_learning.losses import SupConLoss

from go_benchmark import CLASSES
from go_competition_protocol import load_cache, groups_for, episode, rank_decision, rank_metrics, identity_metrics
from go_style_metric import ranking


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
                                    nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        return torch.nn.functional.gelu(x + self.layers(x))


class Recognizer(nn.Module):
    def __init__(self, feature_dim=1376, players=1):
        super().__init__()
        self.feature_net = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(.15),
                                         nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
        self.spatial = nn.Sequential(nn.Conv2d(8, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
                                     Residual(32), Residual(32), Residual(32), nn.Conv2d(32, 8, 1), nn.GELU(),
                                     nn.Flatten(), nn.Linear(8 * 19 * 19, 256), nn.LayerNorm(256), nn.GELU())
        self.shared = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
        self.style = nn.Linear(256, 128)
        self.rank = nn.Linear(256, 10)
        self.identities = nn.Parameter(torch.randn(players, 128) * .01)

    def forward(self, f, maps):
        maps = maps * (64 / maps.sum((2, 3), keepdim=True).clamp_min(1))
        hidden = self.shared(torch.cat([self.feature_net(f), self.spatial(maps)], dim=1))
        embedding = torch.nn.functional.normalize(self.style(hidden), dim=1)
        return embedding, self.rank(hidden)


@torch.no_grad()
def embed_indices(model, indices, features, maps, mean, scale, device, batch=512):
    model.eval()
    embeddings, probabilities = [], []
    for start in range(0, len(indices), batch):
        idx = indices[start:start + batch]
        f = ((np.asarray(features[idx], np.float32) - mean) / scale).clip(-8, 8)
        m = np.asarray(maps[idx], np.float32)
        embedding, logits = model(torch.from_numpy(f).to(device), torch.from_numpy(m).to(device))
        embeddings.append(embedding.cpu().numpy())
        probabilities.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(probabilities)


def evaluate(model, e, features, maps, mean, scale, device):
    all_query = np.concatenate(e['query'])
    all_gallery = np.concatenate(e['gallery'])
    eg, _ = embed_indices(model, all_gallery, features, maps, mean, scale, device)
    eq, probabilities = embed_indices(model, all_query, features, maps, mean, scale, device)
    gallery = eg.reshape(400, 100, -1).mean(1)
    starts = np.concatenate([[0], np.cumsum(e['sizes'])])
    query = np.stack([eq[starts[i]:starts[i + 1]].mean(0) for i in range(400)])
    rank_probability = np.stack([probabilities[starts[i]:starts[i + 1]].mean(0) for i in range(400)])
    metrics = {}
    similarities = {}
    for metric in ['cosine', 'euclidean']:
        order, similarity = ranking(query, gallery, metric)
        metrics[metric] = identity_metrics(order)
        similarities[metric] = similarity
    return metrics, similarities, rank_metrics(e['rank'], rank_decision(rank_probability)), rank_probability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='outputs/go_recognition_cache')
    parser.add_argument('--output', default='outputs/go_neural_recognition')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--seed', type=int, default=777)
    parser.add_argument('--defer-test', action='store_true',help='Do not evaluate held-out test until final ensemble selection is frozen')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    df, features, maps = load_cache(args.cache)
    groups = {p: idx for p, idx in groups_for(df, 0).items() if len(idx) >= 4}
    names = list(groups)
    indices_by_player = list(groups.values())
    rank_by_player = np.array([CLASSES.index(df.iloc[idx[0]]['rank']) for idx in indices_by_player])
    players_by_rank = [np.flatnonzero(rank_by_player == c) for c in range(10)]
    training_indices = np.concatenate(indices_by_player)
    sample = np.asarray(features[rng.choice(training_indices, min(100000, len(training_indices)), replace=False)], np.float32)
    mean, scale = sample.mean(0), sample.std(0).clip(.005)
    np.savez(out / 'normalizer.npz', mean=mean, scale=scale)
    del sample
    val, test = episode(df, 1, 427), episode(df, 2, 913)
    model = Recognizer(features.shape[1], len(names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * args.steps)
    contrast = SupConLoss(temperature=.1)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    history = []
    best_identity, best_rank, stale = -1, -1, 0
    print(f'Neural training players={len(names)}, games={len(training_indices)}, device={device}', flush=True)
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        loss_sum = 0
        for step in range(args.steps):
            selected_players = np.concatenate([rng.choice(players_by_rank[c], 8, replace=False) for c in rng.choice(10, 4, replace=False)])
            batch_idx = np.concatenate([rng.choice(indices_by_player[p], 4, replace=False) for p in selected_players])
            player_labels = torch.from_numpy(np.repeat(selected_players, 4)).to(device)
            rank_labels = torch.from_numpy(np.repeat(rank_by_player[selected_players], 4)).to(device)
            f = ((np.asarray(features[batch_idx], np.float32) - mean) / scale).clip(-8, 8)
            m = torch.from_numpy(np.asarray(maps[batch_idx], np.float32)).to(device)
            if rng.random() < .5:
                m = m.flip(-1)
            if rng.random() < .5:
                m = m.transpose(-1, -2)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=device == 'cuda'):
                embeddings, rank_logits = model(torch.from_numpy(f).to(device), m)
                identity_logits = 24 * embeddings @ torch.nn.functional.normalize(model.identities, dim=1).T
                identity_logits[torch.arange(len(player_labels), device=device), player_labels] -= 24 * .15
                loss_id = torch.nn.functional.cross_entropy(identity_logits, player_labels)
                loss_rank = torch.nn.functional.cross_entropy(rank_logits, rank_labels, label_smoothing=.03)
            loss = contrast(embeddings.float(), player_labels) + .3 * loss_id.float() + .5 * loss_rank.float()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item()
        im, sim, rm, rp = evaluate(model, val, features, maps, mean, scale, device)
        metric = max(im, key=lambda k: im[k]['official_score'])
        item = {'epoch': epoch + 1, 'loss': loss_sum / args.steps, 'identity_metric': metric,
                'identity_validation': im[metric], 'rank_validation': rm, 'seconds': time.time() - start}
        history.append(item)
        print(item, flush=True)
        checkpoint = {'state_dict': model.state_dict(), 'players': len(names), 'feature_dim': features.shape[1]}
        if im[metric]['official_score'] > best_identity:
            best_identity, stale = im[metric]['official_score'], 0
            torch.save({**checkpoint, 'metric': metric}, out / 'best_identity.pt')
            np.savez(out / 'best_identity_validation.npz', similarity=sim[metric])
        else:
            stale += 1
        if rm['official_score'] > best_rank:
            best_rank = rm['official_score']
            torch.save(checkpoint, out / 'best_rank.pt')
            np.savez(out / 'best_rank_validation.npz', probability=rp)
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        if stale >= 4:
            break
    if args.defer_test:
        report={'seed':args.seed,'identity_validation_score':best_identity,'rank_validation_score':best_rank,
                'epochs':len(history),'test_status':'deferred until final ensemble selection','training_players':len(names)}
        (out/'validation_complete.json').write_text(json.dumps(report,indent=2))
        print('NEURAL VALIDATION COMPLETE',report,flush=True)
        return
    ckpt = torch.load(out / 'best_identity.pt', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['state_dict'])
    im, sim, _, _ = evaluate(model, test, features, maps, mean, scale, device)
    identity = im[ckpt['metric']]
    np.savez(out / 'identity_test.npz', similarity=sim[ckpt['metric']], names=test['names'])
    ckpt = torch.load(out / 'best_rank.pt', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['state_dict'])
    _, _, rank, probability = evaluate(model, test, features, maps, mean, scale, device)
    np.savez(out / 'rank_test.npz', probability=probability)
    report = {'protocol': '400 unseen players; 100 gallery games and 5-20 query games per player',
              'identity_validation_score': best_identity, 'identity_heldout_test': identity,
              'rank_validation_score': best_rank, 'rank_heldout_test': rank, 'epochs': len(history)}
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    print('NEURAL HELDOUT', report, flush=True)


if __name__ == '__main__':
    main()
