"""Rebuild the published FMB example from the retained frame indices."""
import numpy as np
import pandas as pd

from scripts.task_preservation import read_windows, reconstruct
from scripts.trajectory_budget import COLUMNS, OUT, RAW, ROOT, WINDOW


def main():
    plan = pd.read_csv(OUT / "fmb_allocation_windows.csv.gz")
    cohort = pd.read_csv(OUT / "fmb_allocation_cohort.csv", dtype={"shard": str})
    example_id = int(cohort.loc[cohort.shard == "001", "episode"].min())
    windows, signals = read_windows("001", [example_id])
    selection = plan.query("episode == @example_id and target == 8 and method == 'adaptive_joint'")
    selection = selection.set_index("start")
    assert selection.index.is_unique and set(windows.start) == set(selection.index)

    raw = pd.read_parquet(
        RAW / "file-001.parquet",
        columns=["episode_index", "frame_index", *COLUMNS],
        filters=[("episode_index", "==", example_id)],
    )
    original = np.column_stack([np.stack(raw[key]) for key in COLUMNS]).astype(float)
    original[:, 3:7] /= np.linalg.norm(original[:, 3:7], axis=1, keepdims=True)
    decoded = original.copy()
    retained = np.ones(len(original), dtype=bool)
    for index, start in enumerate(windows.start):
        kept = np.fromstring(selection.at[start, "indices"], sep=" ", dtype=int)
        decoded[start:start + WINDOW] = reconstruct(signals[index:index + 1], kept)[0]
        retained[start:start + WINDOW] = False
        retained[start + kept] = True

    cols = "px py pz qx qy qz qw fx fy fz tx ty tz".split()
    frame = pd.concat([
        pd.DataFrame(original, columns=cols).add_prefix("original_"),
        pd.DataFrame(decoded, columns=cols).add_prefix("decoded_"),
    ], axis=1)
    frame.insert(0, "retained", retained)
    frame.insert(0, "frame", raw.frame_index.to_numpy())
    frame.insert(0, "episode", example_id)
    frame.to_csv(ROOT / "data/processed/fmb_allocation_example.csv", index=False)


if __name__ == "__main__":
    main()
