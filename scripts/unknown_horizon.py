"""Budgeted encoding with an unknown stopping time and one pending complete window."""
import numpy as np
import pandas as pd

from scripts.stream_budget import training_costs
from scripts.trajectory_budget import (
    OUT, WINDOW, RATES, TARGETS, read_windows, describe_batch, fit_scores,
    nearest_neighbor, candidate_tables,
)


def transitions(target):
    # States are saved pairs of points. A terminal window must absorb all credit.
    base = RATES.index(target)
    states = np.arange(5-base)
    action = base + states[:,None] - states[None,:]
    return action, (action>=0) & (action<len(RATES))


def future_value(curves, stop, target):
    action, feasible = transitions(target)
    costs = np.where(feasible, curves[:,action.clip(0,4)],np.inf)
    terminal = costs[:,:,0].mean(0)
    value = np.zeros_like(terminal)
    for _ in range(10000):
        update = stop*terminal + (1-stop)*(costs+value).min(axis=2).mean(0)
        # Only differences between successor values affect decisions.
        update -= update[0]
        if np.max(np.abs(update-value))<1e-9:
            return update
        value = update
    raise RuntimeError("Continuation values did not converge")


class PendingWindow:
    def __init__(self, target, value):
        self.actions,self.valid = transitions(target)
        self.value = value
        self.credit = 0
        self.pending = None

    def push(self, costs):
        emitted = None
        if self.pending is not None:
            ids = np.flatnonzero(self.valid[self.credit])
            options = self.actions[self.credit,ids]
            next_credit = ids[np.argmin(self.pending[options]+self.value[ids])]
            emitted = self.actions[self.credit,next_credit]
            self.credit = next_credit
        self.pending = costs.copy()
        return emitted

    def finish(self):
        if self.pending is None:
            return None
        action = self.actions[self.credit,0]
        self.pending = None
        self.credit = 0
        return action


def encode_frames(frames, target, value, score):
    """Yield retained global indices from a one-pass normalized frame iterator."""
    bank = PendingWindow(target,value)
    buffer = []
    pending_indices = None
    start = 0
    for frame in frames:
        buffer.append(frame)
        if len(buffer)==WINDOW:
            tables = candidate_tables(np.asarray(buffer)[None],score)
            action = bank.push(np.array([loss.min() for _,loss,_,_,_ in tables]))
            if action is not None:
                yield from pending_indices[action]
            pending_indices = [start+patterns[joint[0]] for patterns,_,_,_,joint in tables]
            start += WINDOW
            buffer.clear()
    final = bank.finish()
    if final is not None:
        yield from pending_indices[final]
    yield from range(start,start+len(buffer))


def oracle(costs,target):
    actions, valid = transitions(target)
    # Exact zero terminal credit; backward induction only for the offline reference.
    v = np.full(len(actions),np.inf)
    v[0] = 0
    path = []
    for c in costs[::-1]:
        scores = np.where(valid,c[actions.clip(0,4)] + v,np.inf)
        path.append(scores.argmin(1))
        v = scores.min(1)
    credit = 0
    emitted = []
    for row in reversed(path):
        new = row[credit]
        emitted.append(actions[credit,new])
        credit = new
    assert credit==0
    return emitted


def run():
    cohort = pd.read_csv(OUT/"fmb_allocation_cohort.csv",dtype={"shard":str})
    dev, raw = read_windows("000",cohort.query("shard=='000'").episode)
    test, x = read_windows("001",cohort.query("shard=='001'").episode)
    lengths = cohort.set_index("episode").frames
    train, costs = describe_batch(raw), training_costs(raw)
    rows = []
    for shape, group in test.groupby("shape"):
        mask = dev["shape"]!=shape
        prior = costs[mask]
        stop = dev.loc[mask,"episode"].nunique()/len(prior)
        cls, score = fit_scores(train[mask],dev.operation[mask])
        knn = nearest_neighbor(train[mask],dev.operation[mask].to_numpy())
        tables = candidate_tables(x[group.index],score)
        g = group.reset_index(drop=True)
        physical = np.column_stack([t[1].min(1) for t in tables])
        outcomes = []
        for patterns,loss,features,_,joint in tables:
            idx = np.arange(len(g))
            feat = features[idx,joint]
            outcomes.append((loss[idx,joint],cls[score(feat).argmax(1)],knn(feat),patterns[joint]))
        for target in TARGETS:
            value = future_value(prior,stop,target)
            for ep, frame in g.groupby("episode"):
                n = int(lengths[ep])
                cut = np.random.default_rng(20261119+ep).integers(WINDOW,n) if n>WINDOW else n
                for scenario, end in [("natural",n),("cut",cut)]:
                    ids = frame.index[:end//WINDOW].to_numpy()
                    bank = PendingWindow(target,value)
                    path = [j for i in ids if (j:=bank.push(physical[i])) is not None]
                    path.append(bank.finish())
                    if ep==g.episode.min() and target==8 and scenario=="cut":
                        # Tail values are copied, so their content cannot affect indices.
                        signals = x[group.index[frame.index]].reshape(-1,13)
                        example = signals[:end]
                        expected = [int(g.start[i])+k for i,j in zip(ids,path) for k in outcomes[j][3][i]]
                        expected.extend(range(len(ids)*WINDOW,len(example)))
                        assert list(encode_frames(iter(example),target,value,score))==expected
                    for method, actions in [("fixed",[RATES.index(target)]*len(ids)),
                                            ("unknown",path),("oracle",oracle(physical[ids],target))]:
                        points = np.take(RATES,actions)
                        credit = target*np.arange(1,len(ids)+1)-np.cumsum(points)
                        assert credit.min()>=0 and credit.max()<=12-target and credit[-1]==0
                        for i,j,b in zip(ids,actions,credit):
                            mse,pred,neighbor,patterns = outcomes[j]
                            rows.append((ep,shape,scenario,end,target,method,int(g.start[i]),
                                         int(g.operation[i]),RATES[j],b,mse[i],pred[i],neighbor[i],
                                         " ".join(map(str,patterns[i]))))
    frame = pd.DataFrame(rows,columns=["episode","shape","scenario","frames","target","method","start",
                                       "operation","kept","points_saved","mse","ridge","knn","indices"])
    frame.to_csv(OUT/"fmb_unknown_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summary, intervals = [], []
    for (scenario,target),g in frame.groupby(["scenario","target"]):
        groups = g.groupby(["episode","method"])
        rmse = np.sqrt(WINDOW*groups.mse.sum()/groups.frames.first()).unstack()
        for metric in ("rmse","ridge","knn"):
            table = rmse if metric=="rmse" else g.assign(hit=g[metric]==g.operation).pivot_table(
                index=["episode","operation"],columns="method",values="hit")
            averages = table.mean() if metric=="rmse" else table.groupby("operation").mean().mean()
            for name,avg in averages.items():
                summary.append((scenario,target,metric,name,avg))
            diff = table.unknown-table.fixed
            matrix = diff.to_numpy()[:,None] if metric=="rmse" else diff.unstack().to_numpy()
            rng = np.random.default_rng(20261119)
            vals = []
            for _ in range(40):
                sample = matrix[rng.integers(len(matrix),size=(100,len(matrix)))]
                ok = np.isfinite(sample).any(1).all(1)
                vals.extend(np.nanmean(sample[ok],axis=1).mean(1))
            intervals.append((scenario,target,metric,*np.quantile(vals,[.025,.975]),len(vals)))
    s = pd.DataFrame(summary,columns=["scenario","target","metric","method","value"])
    s.to_csv(OUT/"fmb_unknown_summary.csv",index=False)
    pd.DataFrame(intervals,columns=["scenario","target","metric","lower95","upper95","valid"]).to_csv(
        OUT/"fmb_unknown_intervals.csv",index=False)
    print(s.pivot(index=["scenario","target","method"],columns="metric",values="value"))


if __name__=="__main__":
    run()
