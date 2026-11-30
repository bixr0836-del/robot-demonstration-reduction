"""Test fixed-budget multiscale proposals and reconstruction-guided refinement."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.reduction import errors
from src.reduction import LIMITS

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ['observation.state.ee_pose', 'observation.force', 'observation.torque']


def features(t, x, scales):
    score = np.zeros(len(t))
    for h in scales:
        for phase in range(2*h):
            anchors = np.arange(phase, len(t), 2*h)
            if len(anchors) < 2:
                continue
            segment = slice(anchors[0], anchors[-1]+1)
            mid = anchors[:-1]+h
            residual = errors(t[segment], x[segment], anchors-anchors[0])
            score[mid] = np.maximum(score[mid], (residual[mid-anchors[0]]/LIMITS).max(axis=1))
    return score


def refine(t, x, uniform, scores=None):
    kept = uniform.copy()
    for _ in range(2):
        for k in range(1,len(kept)-1):
            a, b = kept[k-1], kept[k+1]
            candidates = np.arange(a+1,b)
            if len(candidates) <= 1:
                continue
            if scores is None:
                proposals = candidates[np.argsort(np.abs(candidates-kept[k]),kind='stable')[1:4]]
            else:
                proposals = candidates[np.argsort(-scores[candidates],kind='stable')[:3]]
            proposals = np.unique(np.r_[kept[k],proposals])
            costs = []
            for j in proposals:
                segment = slice(a,b+1)
                deviation = errors(t[segment],x[segment],np.array([0,j-a,b-a]))/LIMITS
                costs.append(np.square(deviation).sum())
            best = np.argmin(costs)
            if costs[best] < costs[np.searchsorted(proposals,kept[k])]-1e-12:
                kept[k] = proposals[best]
    return kept


def run():
    raw=ROOT/'data/raw/fmb'
    rows=[]
    for shard in ('000','001'):
        df=pd.read_parquet(raw/f'file-{shard}.parquet',columns=['episode_index','frame_index',*COLUMNS])
        groups=df.groupby('episode_index')
        complete = [ep for ep,g in groups if len(g)>=10 and np.array_equal(g.frame_index,np.arange(len(g)))]
        ids = np.random.default_rng(2026).choice(complete, size=60, replace=False)
        for ep in ids:
            g=groups.get_group(ep)
            x=np.column_stack([np.stack(g[key]) for key in COLUMNS]).astype(float)
            if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x[:,3:7],axis=1),1,atol=.01):
                continue
            t=np.arange(len(g),dtype=float)
            single=features(t,x,(1,))
            multiscale=features(t,x,(1,2,4))
            for fraction in (.20,.35,.50):
                uniform=np.rint(np.linspace(0,len(t)-1,int(len(t)*fraction))).astype(int)
                def loss(indices):
                    return float(np.sqrt(np.square(errors(t,x,indices)/LIMITS).mean()))
                baseline=loss(uniform)
                for name,score in [('nearby',None),('single',single),('multiscale',multiscale)]:
                    kept=refine(t,x,uniform,score)
                    result=loss(kept)
                    assert result <= baseline+1e-10
                    rows.append((shard,ep,fraction,name,len(kept),baseline,result))
        print('finished shard',shard,flush=True)
    results=pd.DataFrame(rows,columns=['shard','episode','fraction','method','budget','uniform','loss'])
    results.to_csv(ROOT/'results/fmb_refinement.csv',index=False)
    summary=results.groupby(['shard','fraction','method'])[['uniform','loss']].mean()
    summary.to_csv(ROOT/'results/fmb_refinement_summary.csv')
    print(summary)


if __name__=='__main__':
    run()
