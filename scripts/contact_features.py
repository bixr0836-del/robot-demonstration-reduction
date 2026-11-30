"""Compare motion geometry and within-window wrench features on FMB."""
import numpy as np
import pandas as pd

from scripts.nested_features import META, ROOT, fit_predict, metric
from scripts.operation_features import WINDOW
from scripts.refinement_study import COLUMNS


def describe_windows(position, force, torque):
    """Inputs have shape (windows, frames, 3); output one row per window."""
    delta = np.diff(position, axis=1)
    steps = np.linalg.norm(delta, axis=2)
    path = steps.sum(axis=1)
    chord = np.linalg.norm(position[:, -1] - position[:, 0], axis=1)
    values = {"path_straightness": np.divide(chord, path, out=np.zeros_like(path),
                                             where=path > 1e-12)}
    for name, signal in (("force", force), ("torque", torque)):
        magnitude = np.linalg.norm(signal, axis=2)
        q25, median, q75 = np.quantile(magnitude, [.25, .5, .75], axis=1)
        values[f"{name}_level"] = median
        values[f"{name}_iqr"] = q75 - q25
        values[f"{name}_end_shift"] = (np.median(magnitude[:, -4:], axis=1)
                                       - np.median(magnitude[:, :4], axis=1))
        # Correlate magnitudes of synchronous changes, without mixing sensor axes.
        changes = np.linalg.norm(np.diff(signal, axis=1), axis=2)
        a = steps - steps.mean(axis=1, keepdims=True)
        b = changes - changes.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        values[f"{name}_motion_corr"] = np.divide((a*b).sum(axis=1), denom,
                                                  out=np.zeros_like(path), where=denom > 1e-12)
    return pd.DataFrame(values)


def extract(table):
    blocks = []
    for shard, windows in table.groupby("shard"):
        raw = pd.read_parquet(ROOT/f"data/raw/fmb/file-{shard}.parquet",
                              columns=["episode_index", "frame_index", *COLUMNS])
        for episode, group in windows.groupby("episode"):
            frames = raw.loc[raw.episode_index == episode].set_index("frame_index")
            indices = group.start.to_numpy()[:, None] + np.arange(WINDOW)
            if not np.array_equal(indices[:, -1], group.end):
                raise ValueError(f"Window length mismatch in episode {episode}")
            rows = frames.loc[indices.ravel()]
            pose, force, torque = (np.stack(rows[c]).astype(float).reshape(len(group), WINDOW, -1)
                                   for c in COLUMNS)
            block = describe_windows(pose[:, :, :3], force, torque)
            block.index = group.index
            blocks.append(block)
    extra = pd.concat(blocks).sort_index()
    if not extra.index.equals(table.index) or not np.isfinite(extra).all().all():
        raise ValueError("Incomplete feature extraction")
    return extra


def main():
    table = pd.read_csv(ROOT/"data/processed/fmb_operation_features.csv", dtype={"shard": str})
    baseline = table.columns.drop(META).tolist()
    extra = extract(table)
    table = table.join(extra)
    table[META + extra.columns.tolist()].to_csv(ROOT/"data/processed/fmb_contact_features.csv", index=False)
    contact = ["path_straightness", "force_level", "force_iqr", "force_end_shift",
               "torque_level", "torque_iqr", "torque_end_shift"]
    predictions = []
    for shape, test in table[table.shard == "001"].groupby("shape"):
        train = table[(table.shard == "000") & (table["shape"] != shape)]
        for method, cols in [("base32", baseline), ("level_geometry39", baseline + contact),
                             ("coupled41", baseline + extra.columns.tolist())]:
            pred, _ = fit_predict(train, test, cols, len(cols), .01)
            predictions.append(test[META].assign(method=method, predicted=pred))
    predictions = pd.concat(predictions, ignore_index=True)
    rows = []
    for method, group in predictions.groupby("method", sort=False):
        for shape, subset in [("all", group), *group.groupby("shape")]:
            rows.append(dict(method=method, shape=shape, windows=len(subset),
                             episodes=subset.episode.nunique(), macro_recall=metric(subset)))
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT/"results/fmb_contact_ablation.csv", index=False)
    predictions.to_csv(ROOT/"results/fmb_contact_predictions.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
