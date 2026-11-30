from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]

trials = pd.read_csv(root / "results/fmb_refinement.csv", dtype={"shard": str})
rng = np.random.default_rng(2026)
rows = []
for (shard, fraction), group in trials.groupby(["shard", "fraction"]):
    paired = group.pivot(index="episode", columns="method", values="loss")
    uniform = group.groupby("episode").uniform.first()
    for comparison in ("uniform", "single", "nearby"):
        base = uniform if comparison == "uniform" else paired[comparison]
        delta = (base - paired.multiscale).to_numpy()
        sampled = rng.choice(delta, size=(4000, len(delta)), replace=True).mean(axis=1)
        lower, upper = np.quantile(sampled, [.025, .975])
        rows.append((shard, fraction, comparison, len(delta), delta.mean(), lower, upper))
pd.DataFrame(rows, columns=["shard", "fraction", "baseline", "episodes", "improvement", "lower95", "upper95"]).to_csv(
    root / "results/fmb_refinement_intervals.csv", index=False
)
