"""Exact fixed-budget reference under the same squared reconstruction loss."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from src.reduction import edge_errors, errors
from scripts.refinement_study import COLUMNS, features, refine
from src.reduction import LIMITS

ROOT = Path(__file__).resolve().parents[1]


def edge_costs(t, x):
    """Each edge represents reconstructing an interval from its endpoints."""
    n = len(t)
    cost = np.full((n, n), np.inf)
    for start in range(n-1):
        ends = np.arange(start+1, n)
        deviation = edge_errors(t, x, start, ends) / LIMITS
        cost[start, ends] = np.square(deviation).sum(axis=(1, 2))
    return cost


def optimal_paths(cost, budgets):
    n = len(cost)
    accumulated = np.full(n, np.inf)
    accumulated[0] = 0
    predecessors = np.full((max(budgets)+1, n), -1, dtype=int)
    paths = {}
    for count in range(2, max(budgets)+1):
        candidates = accumulated[:, None] + cost
        previous = candidates.argmin(axis=0)
        accumulated = candidates[previous, np.arange(n)]
        predecessors[count] = previous
        if count in budgets:
            indices = [n-1]
            for step in range(count, 1, -1):
                indices.append(predecessors[step, indices[-1]])
            paths[count] = np.array(indices[::-1])
    return paths


def main():
    rows = []
    for shard in ('000', '001'):
        raw = ROOT/'data/raw/fmb'/f'file-{shard}.parquet'
        groups = pd.read_parquet(raw, columns=['episode_index', 'frame_index', *COLUMNS]).groupby('episode_index')
        eligible = [ep for ep, g in groups if 30 <= len(g) <= 240
                    and np.array_equal(g.frame_index, np.arange(len(g)))]
        for ep in np.random.default_rng(73).choice(eligible, 24, replace=False):
            g = groups.get_group(ep)
            x = np.column_stack([np.stack(g[column]) for column in COLUMNS]).astype(float)
            assert np.isfinite(x).all()
            norm = np.linalg.norm(x[:, 3:7], axis=1)
            assert np.allclose(norm, 1, atol=.01)
            x[:, 3:7] /= norm[:, None]
            t = np.arange(len(x), dtype=float)
            fractions = (.2, .35, .5)
            budgets = [int(len(t)*fraction) for fraction in fractions]
            start = perf_counter()
            cost = edge_costs(t, x)
            optima = optimal_paths(cost, budgets)
            exact_seconds = perf_counter()-start
            start = perf_counter()
            score = features(t, x, (1, 2, 4))
            refinements = [refine(t, x, np.rint(np.linspace(0, len(t)-1, k)).astype(int), score) for k in budgets]
            refine_seconds = perf_counter()-start
            for fraction, budget, kept in zip(fractions, budgets, refinements):
                exact = optima[budget]
                assert exact[0] == 0 and exact[-1] == len(t)-1 and np.all(np.diff(exact)>0)
                optimal_loss = np.sqrt(np.square(errors(t, x, exact)/LIMITS).mean())
                actual_loss = np.sqrt(np.square(errors(t, x, kept)/LIMITS).mean())
                np.testing.assert_allclose(optimal_loss**2 * len(t)*4, cost[exact[:-1],exact[1:]].sum(), atol=1e-10)
                assert actual_loss+1e-10 >= optimal_loss
                rows.append((shard, ep, len(t), fraction, budget, optimal_loss, actual_loss,
                             actual_loss-optimal_loss, exact_seconds, refine_seconds))
        print('Completed shard', shard, flush=True)
    result = pd.DataFrame(rows, columns=['shard','episode','frames','fraction','budget','optimal',
                                        'refined','gap','exact_seconds','refine_seconds'])
    result.to_csv(ROOT/'results/fmb_optimality.csv', index=False)
    summary = result.groupby(['shard','fraction'])[['optimal','refined','gap','exact_seconds','refine_seconds']].mean()
    summary.to_csv(ROOT/'results/fmb_optimality_summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
