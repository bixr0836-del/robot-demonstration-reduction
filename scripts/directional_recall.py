"""Run from the project root with python -m scripts.directional_recall."""
import numpy as np
import pandas as pd

from scripts.task_preservation import ROOT, describe_batch, read_windows, reconstruct
from scripts.trajectory_budget import nearest_neighbor


def feature_groups(x):
    # Use signed components in the recorded coordinate frames
    # and use rotation matrix columns for sign-invariant orientation.
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_quat(x[:, :, 3:7].reshape(-1, 4)).as_matrix()
    axes = rot[:, :, :2].reshape(len(x), 16, 6)
    state = np.concatenate([x[:, :, :3], axes, x[:, :, 7:]], axis=2)
    pooled = state.reshape(len(x), 4, 4, -1).mean(axis=2)
    change = describe_batch(x)
    level = pooled.mean(axis=1)
    shift = pooled[:, -1]-pooled[:, 0]
    return {
        "original32": change,
        "state47": np.column_stack([level, change]),
        "shift47": np.column_stack([shift, change]),
        "directional62": np.column_stack([level, shift, change]),
    }


def recall(meta, predicted):
    correct = meta.assign(correct=predicted == meta.operation.to_numpy())
    return correct.groupby(['operation', 'episode']).correct.mean().groupby('operation').mean().mean()


def main():
    cohort = pd.read_csv(ROOT/'results/fmb_allocation_cohort.csv', dtype={'shard': str})
    dev, train = read_windows('000', cohort.query("shard=='000'").episode)
    models = {}
    rows = []
    for name, f in feature_groups(train).items():
        pred = np.empty(len(dev), dtype=int)
        for shape, g in dev.groupby('shape'):
            keep = dev['shape'] != shape
            model = nearest_neighbor(f[keep], dev.operation[keep].to_numpy())
            models[name, shape] = model
            pred[g.index] = model(f[g.index])
        rows.append(('development', 'raw', name, recall(dev, pred)))
    test, x = read_windows('001', cohort.query("shard=='001'").episode)
    saved = pd.read_csv(ROOT/'results/fmb_allocation_windows.csv.gz').query('target==8')
    keys = ['episode', 'start']
    for method in ['raw', 'uniform', 'fixed_joint', 'adaptive_physical', 'adaptive_joint']:
        y = x
        if method != 'raw':
            detail = test[keys].merge(saved.query('method==@method'), on=keys, how='left', validate='one_to_one')
            assert detail.indices.notna().all()
            y = np.empty_like(x)
            for indices, g in detail.groupby('indices'):
                y[g.index] = reconstruct(x[g.index], np.fromstring(indices, sep=' ', dtype=int))
        for name, f in feature_groups(y).items():
            pred = np.empty(len(test), dtype=int)
            for shape, g in test.groupby('shape'):
                pred[g.index] = models[name, shape](f[g.index])
            rows.append(('test', method, name, recall(test, pred)))
    result = pd.DataFrame(rows, columns=['split', 'method', 'features', 'macro_recall'])
    print(result.to_string(index=False))
    result.to_csv(ROOT/'results/fmb_directional_recall.csv', index=False)


if __name__ == '__main__':
    main()
