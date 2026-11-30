"""Window-causal budget decisions with an empirical stochastic continuation cost."""
import numpy as np
import pandas as pd

from scripts.trajectory_budget import (
    RATES, TARGETS, OUT, WINDOW, LIMITS, read_windows, describe_batch, distances,
    fit_scores, nearest_neighbor, candidate_tables, candidates, reconstruct,
)


def training_costs(x):
    columns = []
    for count in RATES:
        best = np.full(len(x), np.inf)
        for kept in candidates(count):
            rebuilt = reconstruct(x, kept)
            loss = np.square(distances(x, rebuilt)/LIMITS).mean((1, 2))
            best = np.minimum(best, loss)
        columns.append(best)
    return np.column_stack(columns)


def continuation(curves, horizon):
    """Expected optimal future cost for each remaining length and exact budget."""
    values = [np.zeros(1)]
    for n in range(1, horizon+1):
        width = 4*n+1
        future = np.full((width, 5), np.inf)
        for j in range(5):
            future[j:j+len(values[-1]), j] = values[-1]
        values.append((curves[:, None, :] + future).min(axis=2).mean(axis=0))
    return values


def decide(current, remaining, units, values):
    """Use only this window, remaining window count and unspent two-point units."""
    steps = np.arange(max(0, units-4*remaining), min(4, units)+1)
    return steps[np.argmin(current[steps] + values[remaining][units-steps])]


def encode_window(window, remaining, units, values, score):
    """Emit retained local indices after precisely one complete window arrives."""
    tables = candidate_tables(window[None],score)
    physical = np.array([t[1].min() for t in tables])
    j = decide(physical,remaining,units,values)
    patterns, _, _, _, joint = tables[j]
    return patterns[joint[0]], units-j


def run():
    manifest = pd.read_csv(OUT/"fmb_allocation_cohort.csv",dtype={"shard":str})
    dev, signals = read_windows("000",manifest.query("shard=='000'").episode)
    test, x = read_windows("001",manifest.query("shard=='001'").episode)
    train = describe_batch(signals)
    costs = training_costs(signals)
    rows = []
    for shape, group in test.groupby("shape"):
        mask = dev["shape"]!=shape
        classes, score = fit_scores(train[mask],dev.operation[mask])
        neighbor = nearest_neighbor(train[mask],dev.operation[mask].to_numpy())
        # Fixed-size systematic sample across ranks of the low-to-high-rate benefit.
        source = costs[mask]
        order = np.argsort(source[:,0]-source[:,-1],kind="stable")
        representative = source[order[((np.arange(128)+.5)*len(source)/128).astype(int)]]
        g = group.reset_index(drop=True)
        horizon = int(g.groupby("episode").size().max())
        policies = {"mean_curve":continuation(representative.mean(0,keepdims=True),horizon),
                    "stochastic":continuation(representative,horizon)}
        tables = candidate_tables(x[group.index],score)
        physical = np.column_stack([t[1].min(1) for t in tables])
        for method, values in policies.items():
            for target in TARGETS:
                for ep, frame in g.groupby("episode"):
                    units = len(frame)*RATES.index(target)
                    for remaining, row in zip(reversed(range(len(frame))),frame.itertuples()):
                        i = row.Index
                        j = decide(physical[i],remaining,units,values)
                        if method=="stochastic" and target==8 and ep==g.episode.min():
                            emitted, balance = encode_window(x[group.index[i]],remaining,units,values,score)
                            assert np.array_equal(emitted,tables[j][0][tables[j][4][i]])
                            assert balance==units-j
                        units -= j
                        patterns, losses, feats, _, joint = tables[j]
                        chosen = joint[i]
                        f = feats[i,chosen][None,:]
                        rows.append((ep,shape,row.start,row.operation,target,method,RATES[j],units,
                                     losses[i,chosen],classes[score(f).argmax()],neighbor(f)[0],
                                     " ".join(map(str,patterns[chosen]))))
                    assert units==0
    stream = pd.DataFrame(rows,columns=["episode","shape","start","operation","target","method",
                                        "kept","units_left","mse","predicted","neighbor","indices"])
    stream.to_csv(OUT/"fmb_stream_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    previous = pd.read_csv(OUT/"fmb_allocation_windows.csv.gz")
    all_rows = pd.concat([stream,previous[previous.method.isin(["fixed_joint","adaptive_joint"])]])
    lengths = manifest.set_index("episode").frames
    summary, intervals = [], []
    for target,g in all_rows.groupby("target"):
        ep = g.groupby(["episode","method"])
        assert (ep.kept.sum()==ep.size()*target).all()
        mse = ep.mse.sum().unstack()
        rmse = np.sqrt(mse.mul(WINDOW/lengths.loc[mse.index],axis=0))
        stats = {"rmse":rmse}
        for key in ("predicted","neighbor"):
            hits = g.assign(hit=g[key]==g.operation)
            stats[key] = hits.pivot_table(index=["episode","operation"],columns="method",values="hit")
        for key, table in stats.items():
            for method in table:
                vec = table[method]
                value = vec.mean() if key=="rmse" else vec.groupby("operation").mean().mean()
                summary.append((target,key,method,value))
            for reference in ("fixed_joint","adaptive_joint","mean_curve"):
                diff = table.stochastic-table[reference]
                d = diff.to_numpy()[:,None] if key=="rmse" else diff.unstack().to_numpy()
                rng = np.random.default_rng(20261119)
                boot = []
                for _ in range(40):
                    b = d[rng.integers(len(d),size=(100,len(d)))]
                    valid = np.isfinite(b).any(1).all(1)
                    boot.extend(np.nanmean(b[valid],axis=1).mean(1))
                intervals.append((target,key,reference,*np.quantile(boot,[.025,.975]),len(boot)))
    s = pd.DataFrame(summary,columns=["target","metric","method","value"])
    s.to_csv(OUT/"fmb_stream_summary.csv",index=False)
    pd.DataFrame(intervals,columns=["target","metric","reference","lower95","upper95","draws"]).to_csv(
        OUT/"fmb_stream_intervals.csv",index=False)
    print(s.pivot(index=["target","method"],columns="metric",values="value"))


if __name__=="__main__":
    run()
