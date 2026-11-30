"""Reproduce official architectures, features, optimizer and losses on Windows.

`tutorial` reproduces the upstream training membership. `disjoint` adds a
strict player-disjoint validation/test protocol (not an exact tutorial run).
Both modes record the distinction and all actual hyperparameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset

from features import ROOT, LEVELS, Cache, rank_features, player_windows
from network import GoRankResNet, GoPlayerResNet


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(path)


def setup(seed=42):
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def environment():
    source=ROOT/'aicup_assignment/source_manifest.json'
    manifest=json.loads(source.read_text()) if source.exists() else {}
    git=subprocess.run(['git','-C',str(ROOT/'official_baseline'),'rev-parse','HEAD'],text=True,capture_output=True)
    commit=git.stdout.strip() if git.returncode==0 else manifest.get('upstream_commit','unknown')
    hashes={name:hashlib.sha256((ROOT/'official_baseline'/name).read_bytes()).hexdigest()
            for name in ['network.py','utils.py']}
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                gpu_memory_gb=torch.cuda.get_device_properties(0).total_memory/1e9 if torch.cuda.is_available() else 0,
                upstream_commit=commit,upstream_file_sha256=hashes)


def membership(cache, protocol, seed=42):
    df = cache.df
    if protocol == 'disjoint':
        players=df.groupby('player_id').agg(rank=('rank','first'),games=('rank','size'))
        players['partition']=0
        rng=np.random.default_rng(20261013)
        for rank in LEVELS:
            ids=players[(players['rank']==rank)&(players.games>=120)].index.to_numpy()
            if len(ids)<80:
                raise ValueError(f'{rank}: need >=80 players with >=120 games for this benchmark')
            rng.shuffle(ids)
            players.loc[ids[:40],'partition']=1
            players.loc[ids[40:80],'partition']=2
        parts=df.player_id.map(players.partition).to_numpy()
        if not df.sgf_hash.is_unique:
            # This official release has 1M unique hashes. Refuse a changed release
            # with duplicated games rather than silently risk cross-split leakage.
            raise ValueError('Duplicate SGFs require rebuilding a hash-isolated benchmark')
        return [np.flatnonzero(parts == i) for i in range(3)]
    # pandas concat(glob sorted) then sample(frac=1, random_state=42), as upstream.
    ordered = np.concatenate([np.flatnonzero(df['rank'].eq(level))
                              for level in sorted(LEVELS, key=lambda s: f'train_{s}.csv')])
    permutation = np.random.RandomState(seed).permutation(len(ordered))
    shuffled = ordered[permutation]
    nval = 100000 if len(df) == 1000000 else max(1, len(df)//10)
    return shuffled[nval:], shuffled[:nval], np.empty(0, np.int64)


class RankDataset(Dataset):
    def __init__(self, cache, indices):
        self.cache = cache
        self.indices = indices
        self.labels = cache.df['rank'].map({s:i for i,s in enumerate(LEVELS)}).to_numpy()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item])
        b, _ = self.cache.get(i)
        return rank_features(b), self.labels[i]


class Triplets(IterableDataset):
    def __init__(self, cache, indices, steps, batch, seed):
        self.cache = cache
        groups = cache.df.iloc[indices].groupby('player_id').groups
        self.games = [np.asarray(g, np.int64) for g in groups.values() if len(g) >= 2]
        if len(self.games) < 2:
            raise ValueError('Need at least two players, with two games each')
        self.count = steps * batch
        self.seed = seed
        self.epoch = 0

    def window(self, game, rng):
        b, f = self.cache.get(game)
        c = self.cache.df['color'].iat[int(game)]
        valid = np.flatnonzero(f <= 2)
        turns = np.flatnonzero(f[valid] == (1 if c == 'B' else 2))
        turns = turns[turns >= 7]
        if not len(turns):
            raise ValueError(f'No eligible player windows in game {game}')
        return player_windows(b, f, c, [rng.integers(len(turns))])[0]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, workers = (info.id, info.num_workers) if info else (0,1)
        rng = np.random.default_rng(self.seed + 1000*self.epoch + wid)
        self.epoch += 1
        for _ in range(self.count//workers):
            a, n = rng.choice(len(self.games), 2, replace=False)
            ai, pi = rng.choice(self.games[a], 2, replace=False)
            ni = rng.choice(self.games[n])
            yield self.window(ai,rng), self.window(pi,rng), self.window(ni,rng)


def make_loader(dataset, batch, workers, shuffle=False):
    return DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, shuffle=shuffle,
                      prefetch_factor=2 if workers else None)


@torch.no_grad()
def validate_rank(model, loader, device, amp):
    model.eval()
    loss, correct, total = 0., 0, 0
    for x, y in loader:
        x, y = x.to(device).float(), y.to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
            value = torch.nn.functional.cross_entropy(logits, y)
        loss += value.item()*len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return dict(val_loss=loss/total, val_acc=correct/total, val_games=total)


@torch.no_grad()
def validate_player(model, loader, device, amp, limit=50):
    model.eval()
    total, losses = 0, 0.
    for i, batch in enumerate(loader):
        n = len(batch[0])
        x = torch.cat(batch).to(device).float()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            a,p,nv = model(x).split(n)
            loss = torch.nn.functional.triplet_margin_loss(a,p,nv,margin=.5)
        losses += loss.item()*n
        total += n
        if i+1 >= limit:
            break
    return dict(val_loss=losses/total, val_triplets=total)


def curves(out, history, task):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = pd.DataFrame(history)
    fig, ax = plt.subplots(1,2 if task=='rank' else 1, figsize=(10,3.6) if task=='rank' else (6,3.6), squeeze=False)
    ax[0,0].plot(data.epoch, data.train_loss, '-o', label='train')
    if 'val_loss' in data:
        ax[0,0].plot(data.epoch, data.val_loss, '-o', label='validation')
    ax[0,0].set(xlabel='Epoch',ylabel='Loss')
    ax[0,0].legend()
    if task=='rank':
        ax[0,1].plot(data.epoch, data.train_acc, '-o', label='train')
        ax[0,1].plot(data.epoch, data.val_acc, '-o', label='validation')
        ax[0,1].set(xlabel='Epoch',ylabel='Accuracy')
        ax[0,1].legend()
    for axis in ax.flat:
        axis.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out/'training_curves.png', dpi=170)
    plt.close(fig)


def train(args):
    setup()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    previous_config=json.loads((out/'config.json').read_text()) if (out/'config.json').exists() else None
    cache = Cache(args.cache)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = device == 'cuda' and not args.fp32
    info = environment()
    write_json(out/'environment.json',info)
    print(json.dumps(info,ensure_ascii=True),flush=True)
    train_idx,val_idx,test_idx = membership(cache,args.protocol)
    config = vars(args).copy()
    config.update(train_games=len(train_idx),val_games=len(val_idx),test_games=len(test_idx),
                  arithmetic='bf16 autocast; fp32 weights' if amp else 'fp32',
                  upstream_defaults=dict(rank_epochs=5,rank_lr=.001,rank_batch=256,
                                         player_epochs=5,player_lr=.0001,player_batch=100,
                                         player_steps=15000,player_margin=.5),
                  architecture='unmodified official_baseline/network.py',
                  storage='losslessly packed; tensors verified bit-exact against official utils.py')
    if args.task == 'rank':
        model = GoRankResNet().to(device)
        loader = make_loader(RankDataset(cache,train_idx),args.batch,args.workers,True)
        val_loader = make_loader(RankDataset(cache,val_idx),args.batch,args.workers)
        lr = args.lr if args.lr is not None else .001
        criterion = torch.nn.CrossEntropyLoss()
    else:
        if args.protocol == 'tutorial':
            train_idx = np.arange(len(cache.df))
            config.update(train_games=len(train_idx),val_games=0,
                          validation_note='Upstream has no held-out validation; best is minimum training loss.')
        model = GoPlayerResNet().to(device)
        loader = make_loader(Triplets(cache,train_idx,args.steps,args.batch,42),args.batch,args.workers)
        val_loader = make_loader(Triplets(cache,val_idx,50,args.batch,970),args.batch,0) if args.protocol == 'disjoint' else None
        lr = args.lr if args.lr is not None else .0001
        criterion = torch.nn.TripletMarginLoss(margin=.5)
    config['actual_learning_rate'] = lr
    if previous_config and (out/'last_checkpoint.pth').exists():
        for key in ['task','cache','protocol','batch','steps','actual_learning_rate','fp32']:
            if previous_config.get(key)!=config.get(key):
                raise ValueError(f'Resume changes {key}; use a new output directory')
    write_json(out/'config.json',config)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr)
    history = []
    best = -1e10 if args.task == 'rank' else 1e10
    start_epoch = 0
    checkpoint = out/'last_checkpoint.pth'
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history,best,start_epoch = state['history'],state['best'],state['epoch']
        torch.set_rng_state(state['torch_rng'].cpu())
        if 'cuda_rng' in state and device == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        print(f'Resuming after epoch {start_epoch}',flush=True)
    if args.task=='player':
        loader.dataset.epoch=start_epoch
    print(f'{args.task} protocol={args.protocol} train={len(train_idx)} val={len(val_idx)} batch={args.batch} epochs={args.epochs} lr={lr}',flush=True)
    for epoch in range(start_epoch,args.epochs):
        epoch_start = time.time()
        model.train()
        total,loss_sum,correct,steps = 0,0.,0,0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if args.task == 'rank':
                x,y = batch
                x,y = x.to(device,non_blocking=True).float(),y.to(device,non_blocking=True)
                n = len(y)
                with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                    logits=model(x)
                    loss=criterion(logits,y)
                correct += (logits.argmax(1)==y).sum().item()
            else:
                n = len(batch[0])
                x=torch.cat(batch).to(device,non_blocking=True).float()
                with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
                    a,p,neg=model(x).split(n)
                    loss=criterion(a,p,neg)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()*n
            total += n
            steps += 1
            if steps % args.log_interval == 0:
                print(f'epoch={epoch+1} step={steps} loss={loss_sum/total:.5f} minutes={(time.time()-epoch_start)/60:.2f}',flush=True)
                write_json(out/'progress.json',dict(status='training',epoch=epoch+1,step=steps,loss=loss_sum/total,minutes=(time.time()-epoch_start)/60))
            if args.task=='player' and steps>=args.steps:
                break
        record=dict(epoch=epoch+1,train_loss=loss_sum/total,steps=steps,train_samples=total)
        if args.task=='rank':
            record['train_acc']=correct/total
            record.update(validate_rank(model,val_loader,device,amp))
            score=record['val_acc']
            improved=score>best
        else:
            if val_loader is not None:
                record.update(validate_player(model,val_loader,device,amp))
            score=record.get('val_loss',record['train_loss'])
            improved=score<best
        record['minutes']=(time.time()-epoch_start)/60
        history.append(record)
        if improved:
            best=score
            torch.save(model.state_dict(),out/'best_model.pth')
            write_json(out/'best_epoch.json',record)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best,
                   epoch=epoch+1,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None)
        torch.save(state,out/'last_checkpoint.tmp')
        (out/'last_checkpoint.tmp').replace(checkpoint)
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        curves(out,history,args.task)
        print(json.dumps(record),flush=True)
    write_json(out/'complete.json',dict(status='training_complete',epochs=len(history),best=best,
                                      training_minutes=sum(r['minutes'] for r in history)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['rank','player'],required=True)
    p.add_argument('--cache',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--protocol',choices=['tutorial','disjoint'],default='tutorial')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--steps',type=int,default=15000)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--lr',type=float)
    p.add_argument('--fp32',action='store_true')
    p.add_argument('--log-interval',type=int,default=100)
    train(p.parse_args())
