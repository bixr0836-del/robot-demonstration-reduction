"""Allocate an exact episode budget across multi-rate 16-frame candidates."""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scripts.task_preservation import (
    ROOT, COLUMNS, WINDOW, LIMITS, candidates, describe_batch, distances,
    fit_scores, read_windows, reconstruct,
)

RATES = (4, 6, 8, 10, 12)
TARGETS = (6, 8)
OUT = ROOT / "results"
RAW = ROOT / "data/raw/fmb"


def cohort():
    metadata = pd.DataFrame(json.loads((RAW/"fmb_episodes.json").read_text())).set_index("global_index")
    previous = set(pd.read_csv(OUT/"fmb_ablation.csv").episode)
    for filename in ("fmb_refinement.csv", "fmb_optimality.csv"):
        previous.update(pd.read_csv(OUT/filename).episode)
    rows = []
    for shard, size in (("000", 600), ("001", 360)):
        source = pd.read_parquet(RAW/f"file-{shard}.parquet", columns=["episode_index","frame_index",*COLUMNS])
        pool = []
        for ep, g in source.groupby("episode_index"):
            if ep in previous or len(g)<WINDOW or len(g)!=metadata.loc[ep,"n_frames"]:
                continue
            x = np.column_stack([np.stack(g[k]) for k in COLUMNS])
            if (np.array_equal(g.frame_index,np.arange(len(g))) and np.isfinite(x).all()
                    and np.allclose(np.linalg.norm(x[:,3:7],axis=1),1,atol=.01)):
                pool.append(ep)
        chosen = np.random.default_rng(20261119+int(shard)).choice(pool,size,replace=False)
        for ep in sorted(chosen):
            rows.append((shard,ep,metadata.loc[ep,"shape"],metadata.loc[ep,"n_frames"]))
    manifest = pd.DataFrame(rows,columns=["shard","episode","shape","frames"])
    assert manifest.episode.is_unique and previous.isdisjoint(manifest.episode)
    return manifest


def allocate(costs, target):
    """Exact multiple-choice knapsack over equally spaced rate increments."""
    windows = len(costs)
    units = windows*(target-RATES[0])//2
    prev = np.full(units+1, np.inf)
    prev[0] = 0
    back = np.zeros((windows,units+1),dtype=np.int8)
    for i, row in enumerate(costs):
        options = np.full((len(RATES),units+1),np.inf)
        for choice, cost in enumerate(row):
            if choice <= units:
                options[choice,choice:] = prev[:units+1-choice]+cost
        back[i] = options.argmin(axis=0)
        prev = options.min(axis=0)
    assert np.isfinite(prev[units])
    path = np.empty(windows,dtype=int)
    for i in reversed(range(windows)):
        path[i] = back[i,units]
        units -= path[i]
    assert units==0 and np.take(RATES,path).sum()==target*windows
    return path


def nearest_neighbor(train, labels):
    center, scale = train.mean(0), train.std(0)
    scale[scale<1e-12] = 1
    tree = cKDTree((train-center)/scale)
    def predict(x):
        ids = tree.query((x-center)/scale,k=5)[1]
        return np.array([np.bincount(labels[idx]).argmax() for idx in ids])
    return predict


def candidate_tables(x, score):
    ref = score(describe_batch(x))
    tables = []
    for count in RATES:
        patterns = np.stack(list(candidates(count)))
        losses, features = [], []
        for kept in patterns:
            rebuilt = reconstruct(x,kept)
            losses.append(np.square(distances(x,rebuilt)/LIMITS).mean(axis=(1,2)))
            features.append(describe_batch(rebuilt))
        loss = np.stack(losses,axis=1)
        feat = np.stack(features,axis=1)
        drift = np.square(score(feat)-ref[:,None]).mean(axis=-1)
        phys = loss.argmin(1)
        joint = np.where(loss <= 1.10**2 * loss.min(1,keepdims=True)+1e-14,drift,np.inf).argmin(1)
        tables.append((patterns, loss, feat, phys, joint))
    return tables


def run():
    manifest = cohort()
    manifest.to_csv(OUT/"fmb_allocation_cohort.csv",index=False)
    dev, train = read_windows("000",manifest.query("shard=='000'").episode)
    test, x = read_windows("001",manifest.query("shard=='001'").episode)
    train = describe_batch(train)
    rows = []
    for shape, group in test.groupby("shape"):
        mask = dev["shape"]!=shape
        classes, score = fit_scores(train[mask],dev.operation[mask])
        neighbor = nearest_neighbor(train[mask],dev.operation[mask].to_numpy())
        g = group.reset_index(drop=True)
        full = describe_batch(x[group.index])
        raw_pred = classes[score(full).argmax(1)]
        raw_neighbor = neighbor(full)
        tables = candidate_tables(x[group.index],score)
        costs = np.column_stack([t[1].min(1) for t in tables])
        for target in TARGETS:
            fixed = np.full(len(g),RATES.index(target))
            adaptive = fixed.copy()
            for ids in g.groupby("episode").indices.values():
                adaptive[ids] = allocate(costs[ids],target)
            for name, allocation, rule in [
                ("uniform", fixed, "uniform"), ("fixed_physical",fixed,"physical"),
                ("fixed_joint",fixed,"joint"), ("adaptive_physical",adaptive,"physical"),
                ("adaptive_joint",adaptive,"joint")]:
                for r in np.unique(allocation):
                    take = np.flatnonzero(allocation==r)
                    patterns, mse, feats, phys, joint = tables[r]
                    choices = {"uniform":np.zeros_like(phys),"physical":phys,"joint":joint}[rule][take]
                    f = feats[take,choices]
                    rows.append(g.iloc[take].assign(
                        target=target, method=name, kept=RATES[r], mse=mse[take,choices],
                        indices=[" ".join(map(str,v)) for v in patterns[choices]],
                        predicted=classes[score(f).argmax(1)], neighbor=neighbor(f),
                        raw_pred=raw_pred[take],raw_neighbor=raw_neighbor[take]))
    results = pd.concat(rows,ignore_index=True)
    results.to_csv(OUT/"fmb_allocation_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(manifest.groupby("shard").frames.agg(["size","sum"]))
    print(len(dev),len(test))
    summarize(results,manifest)


def summarize(results, manifest):
    sizes = manifest.set_index("episode").frames
    rows = []
    for (target,method), g in results.groupby(["target","method"]):
        grouped = g.groupby("episode")
        counts = grouped.kept.sum()
        lengths = sizes.loc[counts.index]
        assert np.array_equal(counts,grouped.size()*target)
        # Incomplete tails are copied verbatim; their squared error is zero.
        rmse = np.sqrt(grouped.mse.sum()*WINDOW/lengths)
        labeled = g.assign(ridge=g.predicted==g.operation,knn=g.neighbor==g.operation,
                           original=g.raw_pred==g.operation,raw_knn=g.raw_neighbor==g.operation)
        cols = ["ridge","knn","original","raw_knn"]
        recalls = labeled.groupby(["episode","operation"])[cols].mean().groupby("operation").mean().mean()
        rows.append(dict(target=target,method=method,rmse=rmse.mean(),
                         retained=(counts+lengths%WINDOW).sum()/lengths.sum(),**recalls))
    pd.DataFrame(rows).to_csv(OUT / "fmb_allocation_summary.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__=="__main__":
    run()
