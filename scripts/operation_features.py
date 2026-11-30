"""Extract fixed-window features and evaluate operation recognition across FMB shards."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from scripts.refinement_study import COLUMNS
from src.reduction import errors

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("position", "orientation", "force", "torque")
WINDOW = 16


def describe(x):
    t = np.arange(len(x), dtype=float)
    values = {}
    # First differences retain information about sustained motion.
    rotation = Rotation.from_quat(x[:, 3:7])
    increments = [np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1),
                  (rotation[:-1].inv() * rotation[1:]).magnitude(),
                  np.linalg.norm(np.diff(x[:, 7:10], axis=0), axis=1),
                  np.linalg.norm(np.diff(x[:, 10:], axis=0), axis=1)]
    for name, samples in zip(CHANNELS, increments):
        values[f"{name}_step_mean"] = samples.mean()
        values[f"{name}_step_p90"] = np.quantile(samples, .9)
    for h in (1, 2, 4):
        residual = np.array([
            errors(t[i-h:i+h+1], x[i-h:i+h+1], [0, 2*h])[h]
            for i in range(h, len(x)-h)
        ])
        for name, samples in zip(CHANNELS, residual.T):
            values[f"{name}_h{h}_mean"] = samples.mean()
            values[f"{name}_h{h}_p90"] = np.quantile(samples, .9)
    assert len(values) == 32
    return values


def windows():
    raw = ROOT / "data/raw/fmb"
    meta = pd.DataFrame(json.loads((raw/"fmb_episodes.json").read_text())).set_index("global_index")
    tasks = pd.read_parquet(raw/"tasks.parquet").reset_index().set_index("task_index").task
    main_ids = pd.read_csv(ROOT/"results/fmb_ablation.csv").episode.unique()
    second_ids = pd.read_csv(ROOT/"results/fmb_refinement.csv", dtype={"shard":str}).query("shard=='001'").episode.unique()
    for shard, ids in [("000", main_ids), ("001", second_ids)]:
        source = pd.read_parquet(raw/f"file-{shard}.parquet", columns=["episode_index","frame_index","task_index",*COLUMNS])
        for ep, group in source[source.episode_index.isin(ids)].groupby("episode_index"):
            x = np.column_stack([np.stack(group[key]) for key in COLUMNS]).astype(float)
            assert len(group) == meta.loc[ep,"n_frames"] and np.array_equal(group.frame_index, np.arange(len(group)))
            assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x[:,3:7],axis=1),1,atol=.01)
            labels = group.task_index.to_numpy()
            boundaries = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1])+1, len(labels)]
            for a,b in zip(boundaries[:-1],boundaries[1:]):
                for i in range(a,b-WINDOW+1,WINDOW):
                    yield dict(shard=shard,episode=ep,shape=meta.loc[ep,"shape"],start=i,
                               end=i+WINDOW-1,operation=tasks.loc[labels[i]],**describe(x[i:i+WINDOW]))


def evaluate(table):
    main = table[table.shard=="000"]
    external = table[table.shard=="001"]
    metadata = ["shard","episode","shape","start","end","operation"]
    features = [col for col in table if col not in metadata]
    results = []
    for shape, test in external.groupby("shape"):
        train = main[main["shape"]!=shape]
        assert set(train.episode).isdisjoint(test.episode)
        classes = sorted(train.operation.unique())
        for mode, selected in [
            ("pose",[c for c in features if c.startswith(("position","orientation"))]),
            ("wrench",[c for c in features if c.startswith(("force","torque"))]),
            ("single",[c for c in features if "_h2_" not in c and "_h4_" not in c]),
            ("multiscale",features),
        ]:
            a = train[selected].to_numpy()
            b = test[selected].to_numpy()
            center, spread = a.mean(0), a.std(0)
            spread[spread<1e-12] = 1
            a = np.column_stack([(a-center)/spread,np.ones(len(a))])
            b = np.column_stack([(b-center)/spread,np.ones(len(b))])
            targets = train.operation.to_numpy()[:,None] == np.array(classes)[None,:]
            # Equal total training weight for each operation class.
            weights = (1/targets.sum(0))[targets.argmax(1)]
            reg = np.eye(a.shape[1])*.01
            reg[-1,-1] = 0
            model = np.linalg.solve(a.T@(a*weights[:,None])+reg, a.T@(targets*weights[:,None]))
            predicted = np.array(classes)[(b@model).argmax(1)]
            results.append(test[metadata].assign(method=mode,predicted=predicted))
    return pd.concat(results, ignore_index=True)


if __name__=="__main__":
    table = pd.DataFrame(windows())
    table.to_csv(ROOT/"data/processed/fmb_operation_features.csv",index=False)
    predictions = evaluate(table)
    predictions.to_csv(ROOT/"results/fmb_operation_predictions.csv",index=False)
    per_episode = predictions.assign(correct=predictions.operation==predictions.predicted).groupby(
        ["method","operation","episode"]).correct.mean()
    recall = per_episode.groupby(["method","operation"]).mean().unstack()
    recall["macro_recall"] = recall.mean(axis=1)
    recall.to_csv(ROOT/"results/fmb_operation_metrics.csv")
    coverage=table.groupby(["shard","operation"]).agg(windows=("episode","size"),episodes=("episode","nunique"))
    coverage.to_csv(ROOT/"results/fmb_operation_coverage.csv")
    print(coverage)
    print(recall.round(3))
