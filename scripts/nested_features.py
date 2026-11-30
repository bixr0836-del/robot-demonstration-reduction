"""Nested shape holdout for sparse feature selection, with external evaluation."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META = ["shard", "episode", "shape", "start", "end", "operation"]


def fit_predict(train, test, columns, count, penalty):
    a = train[columns].to_numpy()
    b = test[columns].to_numpy()
    center, spread = a.mean(0), a.std(0)
    spread[spread < 1e-12] = 1
    a, b = (a-center)/spread, (b-center)/spread
    classes, labels = np.unique(train.operation, return_inverse=True)
    # Rank by class-balanced Fisher ratio, computed anew inside each fold.
    means = np.array([a[labels==k].mean(0) for k in range(len(classes))])
    within = np.array([a[labels==k].var(0) for k in range(len(classes))]).mean(0)
    chosen = np.argsort(-means.var(0)/(within+1e-8), kind="stable")[:count]
    a = np.column_stack([a[:, chosen], np.ones(len(a))])
    b = np.column_stack([b[:, chosen], np.ones(len(b))])
    targets = np.eye(len(classes))[labels]
    weights = 1 / np.bincount(labels)[labels]
    regularizer = np.diag([penalty]*len(chosen)+[0])
    coef = np.linalg.solve(a.T @ (a*weights[:,None])+regularizer, a.T @ (targets*weights[:,None]))
    return classes[(b@coef).argmax(1)], [columns[i] for i in chosen]


def metric(frame):
    return frame.assign(correct=frame.operation==frame.predicted).groupby(
        ["operation","episode"]).correct.mean().groupby("operation").mean().mean()


def main():
    table = pd.read_csv(ROOT/"data/processed/fmb_operation_features.csv", dtype={"shard":str})
    features = [col for col in table if col not in META]
    development = table[table.shard=="000"]
    external = table[table.shard=="001"]
    predictions, selected = [], []
    for shape, test in external.groupby("shape"):
        dev = development[development["shape"]!=shape]
        scores = {}
        for count in (4,8,12,16,24,32):
            for penalty in (.01,.1,1):
                inner = []
                for validation_shape, validation in dev.groupby("shape"):
                    train = dev[dev["shape"]!=validation_shape]
                    pred, _ = fit_predict(train, validation, features, count, penalty)
                    inner.append(validation[META].assign(predicted=pred))
                scores[count,penalty] = metric(pd.concat(inner))
        for method in ("nested", "all32_tuned", "budget16"):
            options = scores if method=="nested" else {k:v for k,v in scores.items() if k[0]==32}
            if method=="budget16":
                options = {k:v for k,v in scores.items() if k[0] <= 16}
            count, penalty = max(options, key=lambda key:(options[key],-key[0],-key[1]))
            pred, cols = fit_predict(dev, test, features, count, penalty)
            predictions.append(test[META].assign(method=method,predicted=pred))
            selected.append(dict(shape=shape,method=method,count=count,penalty=penalty,
                                 inner_recall=options[count,penalty],features="|".join(cols)))
    p = pd.concat(predictions,ignore_index=True)
    p.to_csv(ROOT/"results/fmb_nested_predictions.csv",index=False)
    pd.DataFrame(selected).to_csv(ROOT/"results/fmb_nested_selection.csv",index=False)
    summary = []
    for method, group in p.groupby("method"):
        summary.append(dict(method=method,macro_recall=metric(group),
                            recall_without_rare_move_up=metric(group[group.operation!="move_up"])))
    frequency = pd.Series(
        col
        for row in selected if row["method"] == "budget16"
        for col in row["features"].split("|")
    ).value_counts().reindex(features, fill_value=0).rename("selected_folds")
    frequency.to_csv(ROOT/"results/fmb_nested_stability.csv")
    # Exclude the rare class in this sensitivity interval; resample whole
    # episodes so correlated windows and multiple labels stay together.
    common = p[p.operation != "move_up"]
    paired = common.assign(correct=common.operation == common.predicted).pivot_table(
        index=["episode","operation"],columns="method",values="correct")
    difference = (paired.budget16-paired.all32_tuned).unstack().to_numpy()
    rng = np.random.default_rng(2026)
    samples = difference[rng.integers(len(difference),size=(4000,len(difference)))]
    keep = np.isfinite(samples).any(axis=1).all(axis=1)
    interval = np.quantile(np.nanmean(samples[keep],axis=1).mean(axis=1), [.025,.975])
    pd.DataFrame([dict(lower95=interval[0], upper95=interval[1],
                       valid_replicates=int(keep.sum()))]).to_csv(ROOT/"results/fmb_nested_interval.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(frequency.nlargest(6).to_string())
    print(interval)
    print(pd.DataFrame(selected)[["shape","method","count","penalty"]].to_string(index=False))
    pd.DataFrame(summary).to_csv(ROOT/"results/fmb_nested_summary.csv",index=False)


if __name__ == "__main__":
    main()
