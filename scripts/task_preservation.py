"""Fixed-rate compression evaluated by physical and downstream task distortion."""
import json

import numpy as np
import pandas as pd

from scripts.operation_features import ROOT, COLUMNS, WINDOW
from src.reduction import LIMITS


def distances(a, b):
    delta = a - b
    chord = np.minimum(np.linalg.norm(delta[..., 3:7], axis=-1),
                       np.linalg.norm((a+b)[..., 3:7], axis=-1))
    return np.stack([np.linalg.norm(delta[..., :3], axis=-1),
                     4*np.arcsin(np.clip(chord/2, 0, 1)),
                     np.linalg.norm(delta[..., 7:10], axis=-1),
                     np.linalg.norm(delta[..., 10:], axis=-1)], axis=-1)


def describe_batch(x):
    series = [distances(x[:, 1:], x[:, :-1])]
    for h in (1, 2, 4):
        left, right = x[:, :-2*h], x[:, 2*h:]
        mid = (left+right)/2
        q, r = left[..., 3:7], right[..., 3:7]
        summed = q + np.where((q*r).sum(-1, keepdims=True)>=0, r, -r)
        mid[..., 3:7] = summed / np.linalg.norm(summed, axis=-1, keepdims=True)
        series.append(distances(mid, x[:, h:-h]))
    return np.concatenate([np.stack([s.mean(1), np.quantile(s, .9, axis=1)],
                                    axis=-1).reshape(len(x), 8) for s in series], axis=1)


def read_windows(shard, ids):
    folder = ROOT/'data/raw/fmb'
    shapes = pd.DataFrame(json.loads((folder/'fmb_episodes.json').read_text())).set_index('global_index')
    records = pd.read_parquet(folder/f'file-{shard}.parquet', columns=['episode_index','frame_index','task_index',*COLUMNS])
    metadata, blocks = [], []
    for ep, g in records[records.episode_index.isin(ids)].groupby('episode_index'):
        assert np.array_equal(g.frame_index, np.arange(len(g))) and len(g)==shapes.loc[ep,'n_frames']
        x = np.column_stack([np.stack(g[c]) for c in COLUMNS]).astype(float)
        norms = np.linalg.norm(x[:,3:7], axis=1, keepdims=True)
        assert np.allclose(norms, 1, atol=.01) and np.isfinite(x).all()
        x[:,3:7] /= norms
        labels = g.task_index.to_numpy()
        for i in range(0, len(x)-WINDOW+1, WINDOW):
            votes = np.bincount(labels[i:i+WINDOW])
            metadata.append((ep, shapes.loc[ep,'shape'], i, votes.argmax(), votes.max()))
            blocks.append(x[i:i+WINDOW])
    return pd.DataFrame(metadata,columns=['episode','shape','start','operation','votes']), np.stack(blocks)


def candidates(count):
    base = np.rint(np.linspace(0, WINDOW-1, count)).astype(int)
    yield base
    for j in range(1, count-1):
        for shift in (-1, 1):
            variant = base.copy()
            variant[j] += shift
            if np.all(np.diff(variant)>0):
                yield variant


def reconstruct(x, kept):
    grid = np.arange(WINDOW)
    right = kept[np.searchsorted(kept, grid).clip(1)]
    left = kept[np.searchsorted(kept, grid).clip(1)-1]
    weight = ((grid-left)/(right-left))[None,:,None]
    a, b = x[:,left], x[:,right]
    out = a*(1-weight) + b*weight
    q, r = a[...,3:7], b[...,3:7]
    dot = (q*r).sum(-1, keepdims=True)
    angle = np.arccos(np.clip(abs(dot),0,1))/np.pi
    out[...,3:7] = ((1-weight)*np.sinc((1-weight)*angle)*q
                     + weight*np.sinc(weight*angle)*np.where(dot>=0,r,-r))/np.sinc(angle)
    return out


def fit_scores(x, labels):
    classes, y = np.unique(labels, return_inverse=True)
    mean, scale = x.mean(0), x.std(0)
    scale[scale<1e-12] = 1
    def design(features):
        z = (features-mean)/scale
        return np.concatenate([z, np.ones((*z.shape[:-1],1))],axis=-1)
    a = design(x)
    w = 1/np.bincount(y)[y]
    reg = np.diag([.01]*x.shape[1]+[0])
    model = np.linalg.solve(a.T@(w[:,None]*a)+reg, a.T@(w[:,None]*np.eye(len(classes))[y]))
    return classes, lambda features: design(features)@model


def main():
    first = pd.read_csv(ROOT/'results/fmb_ablation.csv').episode.unique()
    second = pd.read_csv(ROOT/'results/fmb_refinement.csv',dtype={'shard':str}).query("shard=='001'").episode.unique()
    assert set(first).isdisjoint(second)
    dev, train = read_windows('000', first)
    test, x = read_windows('001', second)
    train, full = describe_batch(train), describe_batch(x)
    rows = []
    for count in (4, 6, 8):
        patterns = list(candidates(count))
        features, losses = [], []
        for kept in patterns:
            rebuilt = reconstruct(x, kept)
            features.append(describe_batch(rebuilt))
            losses.append(np.sqrt(((distances(x,rebuilt)/LIMITS)**2).mean(axis=(1,2))))
        features, losses = np.stack(features,axis=1), np.stack(losses,axis=1)
        for shape, g in test.groupby('shape'):
            mask = dev['shape']!=shape
            classes, score = fit_scores(train[mask], dev.operation[mask])
            reference = score(full[g.index])
            scores = score(features[g.index])
            physical = losses[g.index]
            best = physical.argmin(1)
            ix = np.arange(len(g))
            drift = ((scores-reference[:,None])**2).mean(2)
            allowed = physical <= 1.10*physical.min(1,keepdims=True)+1e-12
            joint = np.where(allowed, drift, np.inf).argmin(1)
            for method, pick in [('uniform',np.zeros(len(g),int)),('physical',best),('joint',joint)]:
                rows.append(g.assign(kept=count, method=method, predicted=classes[scores[ix,pick].argmax(1)],
                                     original=classes[reference.argmax(1)],loss=physical[ix,pick],
                                     indices=[' '.join(map(str,patterns[k])) for k in pick]))
    results = pd.concat(rows)
    results.to_csv(ROOT/'results/fmb_task_preservation_windows.csv',index=False)
    results['correct'] = results.operation==results.predicted
    results['raw_correct'] = results.operation==results.original
    results['agreement'] = results.predicted==results.original
    summary = []
    for (count, method), g in results.groupby(['kept','method']):
        recall = g.groupby(['operation','episode'])[['correct','raw_correct']].mean().groupby('operation').mean().mean()
        avg = g.groupby('episode')[['loss','agreement']].mean().mean()
        summary.append(dict(kept=count,method=method,recall=recall.correct,raw_recall=recall.raw_correct,**avg))
    out = pd.DataFrame(summary)
    out.to_csv(ROOT/'results/fmb_task_preservation_summary.csv',index=False)
    intervals = []
    for count, group in results.groupby("kept"):
        paired = group.pivot_table(index=["episode","operation"],columns="method",values="correct")
        diff = (paired.joint-paired.physical).unstack().to_numpy()
        rng = np.random.default_rng(2026)
        sampled = diff[rng.integers(len(diff),size=(4000,len(diff)))]
        valid = np.isfinite(sampled).any(axis=1).all(axis=1)
        draws = np.nanmean(sampled[valid],axis=1).mean(axis=1)
        lo, hi = np.quantile(draws,[.025,.975])
        intervals.append(dict(kept=count, lower95=lo, upper95=hi, draws=int(valid.sum())))
    pd.DataFrame(intervals).to_csv(ROOT/"results/fmb_task_preservation_intervals.csv",index=False)
    print(out.to_string(index=False))


if __name__=='__main__':
    main()
