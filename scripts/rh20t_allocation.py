"""Reproduce the RH20T comparison under the same budgets as the FMB main study."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.reduction import LIMITS
from scripts.task_preservation import WINDOW, candidates, distances, reconstruct
from scripts.trajectory_budget import RATES, TARGETS, allocate


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/rh20t_pilot"
COLUMNS = [
    "episode_index", "frame_index", "timestamp",
    "observation.state.ee_pose", "observation.force", "observation.torque",
]


def load_episodes():
    frames = pd.read_parquet(RAW / "data/chunk-000/file-000.parquet", columns=COLUMNS)
    metadata = pd.read_parquet(RAW / "meta/episodes/chunk-000/file-000.parquet", columns=['episode_index', 'length'])
    lengths = metadata.set_index('episode_index').length
    assert lengths.index.is_unique
    assert set(frames.episode_index) == set(lengths.index)
    for episode, records in frames.groupby('episode_index'):
        records = records.sort_values('frame_index')
        assert len(records) == lengths[episode]
        assert np.array_equal(records.frame_index, np.arange(len(records)))
        assert np.allclose(np.diff(records.timestamp), 0.1, rtol=0, atol=3e-6)
        signals = np.column_stack([np.stack(records[column]) for column in COLUMNS[3:]]).astype(float)
        assert np.isfinite(signals).all()
        norms = np.linalg.norm(signals[:, 3:7], axis=1, keepdims=True)
        assert np.allclose(norms, 1, atol=0.01)
        signals[:, 3:7] /= norms
        yield episode, signals


def episode_results(episode, signals):
    length = len(signals)
    window_count, tail = divmod(length, WINDOW)
    windows = signals[:window_count * WINDOW].reshape(window_count, WINDOW, signals.shape[-1])
    costs, uniform = [], []
    for count in RATES:
        losses = np.stack([
            np.square(distances(windows, reconstruct(windows, kept)) / LIMITS).mean(axis=(1, 2))
            for kept in candidates(count)
        ], axis=1)
        uniform.append(losses[:, 0])
        costs.append(losses.min(axis=1))
    costs = np.column_stack(costs)
    for target in TARGETS:
        rate = RATES.index(target)
        allocation = allocate(costs, target) if window_count else np.empty(0, dtype=int)
        assert np.take(RATES, allocation).sum() == window_count * target
        errors = {
            'uniform': uniform[rate],
            'fixed_physical': costs[:, rate],
            'adaptive_physical': costs[np.arange(window_count), allocation],
        }
        for method, window_mse in errors.items():
            yield dict(episode=episode, target=target, method=method, frames=length,
                       retained=window_count * target + tail,
                       rmse=np.sqrt(WINDOW * window_mse.sum() / length))


def main():
    details = pd.DataFrame([
        row for episode, signals in load_episodes() for row in episode_results(episode, signals)
    ])
    summary = []
    for target, rows in details.groupby('target'):
        rmse = rows.pivot(index='episode', columns='method', values='rmse')
        frame_counts = rows.drop_duplicates('episode')
        gain = rmse.uniform - rmse.adaptive_physical
        rng = np.random.default_rng(20261119)
        draws = rng.choice(gain.to_numpy(), (4000, len(gain))).mean(axis=1)
        lower, upper = np.quantile(draws, [0.025, 0.975])
        summary.append(dict(target=target, episodes=len(rmse), frames=frame_counts.frames.sum(),
                            retained=frame_counts.retained.sum(),
                            retained_ratio=frame_counts.retained.sum() / frame_counts.frames.sum(),
                            **rmse.mean().to_dict(), improved=(gain > 1e-12).sum(),
                            tied=(gain.abs() <= 1e-12).sum(), worse=(gain < -1e-12).sum(),
                            uniform_gain_lower95=lower, uniform_gain_upper95=upper))
    output = ROOT / 'results'
    details.to_csv(output / 'rh20t_allocation_episodes.csv', index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(output / 'rh20t_allocation_summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
