"""Evaluate local interpolation residuals across held-out object shapes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.reduction import errors
from src.reduction import LIMITS

root=Path(__file__).resolve().parents[1]
raw=root/'data/raw/fmb'
keys=['observation.state.ee_pose','observation.force','observation.torque']
df=pd.read_parquet(raw/'file-000.parquet',columns=['episode_index','frame_index','task_index',*keys])
meta=pd.DataFrame(json.loads((raw/'fmb_episodes.json').read_text())).set_index('global_index')
labels=pd.read_parquet(raw/'tasks.parquet').reset_index().set_index('task_index').task
eligible=[]
groups=df.groupby('episode_index')
for ep,g in groups:
    x=np.column_stack([np.stack(g[k]) for k in keys])
    if (len(g)==meta.loc[ep,'n_frames'] and len(g)>=10 and np.array_equal(g.frame_index,np.arange(len(g))) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x[:,3:7],axis=1),1,atol=.01)):
        eligible.append(ep)
rng=np.random.default_rng(2026)
# Seeded sampling from complete eligible episodes of the downloaded shard.
chosen=sorted(rng.choice(eligible,200,replace=False))
rows=[]
pieces=[]
for ep in chosen:
    g=groups.get_group(ep)
    shape=str(meta.loc[ep,'shape'])
    x=np.column_stack([np.stack(g[k]) for k in keys]).astype(float)
    x[:,3:7]/=np.linalg.norm(x[:,3:7],axis=1)[:,None]
    n=len(x)
    t=np.arange(n,dtype=float)
    f=np.zeros((n,4))
    for parity in (0,1):
        keep=np.unique(np.r_[0,np.arange(parity,n,2),n-1])
        missing=np.setdiff1d(np.arange(n),keep)
        f[missing]=errors(t,x,keep)[missing]/LIMITS
    for fraction in (.2,.35,.5):
        budget=max(2,int(n*fraction))
        for mask in range(17):
            cols=[i for i in range(4) if mask & (1<<i)]
            if mask==16:
                # Reserve temporal coverage: one locally salient sample per bin.
                bins=np.array_split(np.arange(1,n-1),budget-2)
                salience=f.max(axis=1)
                keep=np.r_[0,[b[np.argmax(salience[b])] for b in bins],n-1].astype(int)
            elif cols:
                score=f[1:-1,cols].max(axis=1)
                keep=np.sort(np.r_[0,1+np.argsort(-score,kind='stable')[:budget-2],n-1])
            else:
                keep=np.rint(np.linspace(0,n-1,budget)).astype(int)
            squared=((errors(t,x,keep)/LIMITS)**2).mean(axis=1)
            rows.append((ep,shape,n,fraction,mask,np.sqrt(squared.mean())))
            for task,indices in g.groupby('task_index').indices.items():
                pieces.append((ep,shape,fraction,mask,labels.loc[task],len(indices),np.sqrt(squared[indices].mean())))
metrics=pd.DataFrame(rows,columns=['episode','shape','frames','fraction','mask','loss'])
metrics.to_csv(root/'results/fmb_ablation.csv',index=False)
folds=[]
for (shape,frac),test in metrics.groupby(['shape','fraction']):
    train=metrics[(metrics['shape']!=shape)&(metrics.fraction==frac)&(metrics['mask'].between(1,15))]
    best=train.groupby(['mask','shape']).loss.mean().groupby('mask').mean().idxmin()
    for name,mask in [('selected',best),('pose',3),('wrench',12),('all',15),('uniform',0),('window_all',16)]:
        folds.append(test[test['mask']==mask].assign(method=name))
out=pd.concat(folds)
out.to_csv(root/'results/fmb_holdout.csv',index=False)
skills=pd.DataFrame(pieces,columns=['episode','shape','fraction','mask','skill','frames','loss'])
skills.groupby(['fraction','mask','skill']).agg(mean_episode_loss=('loss','mean'),episodes=('episode','size')).to_csv(root/'results/fmb_by_skill.csv')
print('eligible',len(eligible),'selected',len(chosen),'frames',sum(len(groups.get_group(ep)) for ep in chosen),'shape counts',meta.loc[chosen,'shape'].value_counts().to_dict())
print(out.groupby(['fraction','method','shape']).loss.mean().groupby(['fraction','method']).mean().unstack())
