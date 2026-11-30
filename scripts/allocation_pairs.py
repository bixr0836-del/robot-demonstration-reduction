"""Paired trajectory-level comparison of adaptive physical and uniform selection."""
import numpy as np
import pandas as pd
from scripts.task_preservation import ROOT, WINDOW


def main():
    out = ROOT / 'results'
    windows = pd.read_csv(out/'fmb_allocation_windows.csv.gz')
    frames = pd.read_csv(out/'fmb_allocation_cohort.csv').set_index('episode').frames
    rows = []
    for target, group in windows.groupby('target'):
        sums = group.groupby(['episode', 'method']).mse.sum().unstack()
        rmse = np.sqrt(sums.mul(WINDOW / frames.loc[sums.index], axis=0))
        counts = group.groupby(['episode', 'method']).kept.sum().unstack()
        assert counts.uniform.equals(counts.adaptive_physical)
        gain = rmse.uniform - rmse.adaptive_physical
        rng = np.random.default_rng(20261119)
        draws = rng.choice(gain.to_numpy(), size=(4000, len(gain))).mean(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        rows.append(dict(target=target, episodes=len(gain), improved=(gain>0).sum(),
                         tied=(gain==0).sum(), worse=(gain<0).sum(), mean_gain=gain.mean(),
                         lower95=low, upper95=high))
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(out/'fmb_allocation_pairs.csv', index=False)


if __name__ == '__main__':
    main()
