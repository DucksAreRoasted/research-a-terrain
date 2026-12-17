"""Diagnostics after locking the candidate. No update or selection on final tiles."""

import json

import numpy as np
import pandas as pd
from m71_contacts import evaluate
from m71b_eval import MODES, OUT, PRIOR, SPLITS, STEPS, audit_previous, load


def audit():
    old = pd.concat([audit_previous(step) for step in STEPS], ignore_index=True)
    old.to_csv(OUT / "audit.csv", index=False)
    print("Label changes", int((old.mjSafe != old.alignedSafe).sum()))
    for mode in MODES[:3]:
        print(
            mode,
            int((old[mode + "Safe"] != old.alignedSafe).sum()),
            int((old[mode + "Safe"] > old.alignedSafe).sum()),
        )


def timing():
    rows = []
    for mode in MODES[1:]:
        for step in STEPS:
            p = PRIOR if mode in ["joint", "control"] else OUT
            rec = json.loads((p / f"{mode}_{step}.json").read_text())
            rows.append(
                {
                    k: rec[k]
                    for k in (
                        "mode",
                        "step",
                        "batch",
                        "updates",
                        "windows",
                        "strikes",
                        "median8",
                        "p958",
                    )
                }
            )
    speed = pd.DataFrame(rows)
    speed.to_csv(OUT / "speed.csv", index=False)
    print(speed.groupby("mode").median8.median())


def diagnostics(name, modes):
    # Cluster all checkpoints and command traces from a physical tile together.
    data = pd.concat(
        [pd.read_csv(OUT / f"eval_{s}_{name}.csv") for s in STEPS], ignore_index=True
    )
    assert not data.duplicated(["step", "j", "t"]).any()
    cluster = data.groupby(["row", "kind"])
    rng = np.random.default_rng(712)
    ids = rng.integers(0, cluster.ngroups, size=(10000, cluster.ngroups))
    lines = []
    for mode in modes[1:]:
        for metric in ("Err", "Optimistic"):
            tiles = cluster.agg(
                n=("t", "size"),
                a=("original" + metric, "sum"),
                b=(mode + metric, "sum"),
            ).to_numpy()
            boot = tiles[ids].sum(1)
            lo, hi = np.percentile(
                100 * (boot[:, 2] - boot[:, 1]) / boot[:, 0], [2.5, 97.5]
            )
            lines.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "low_pp": lo,
                    "high_pp": hi,
                    "delta_pp": 100 * (tiles[:, 2] - tiles[:, 1]).sum() / len(data),
                }
            )
    pd.DataFrame(lines).to_csv(OUT / f"{name}_uncertainty.csv", index=False)
    print(
        name,
        len(data),
        "episodes",
        data.groupby(["step", "j"]).ngroups,
        "unsafe",
        int((1 - data.mjSafe).sum()),
        "terminal",
        int(data.mjFall.sum()),
        flush=True,
    )
    split, rows, seed = SPLITS[name]
    frames = []
    for s in STEPS:
        frames.append(
            evaluate(
                s,
                directory=OUT,
                name=name,
                split=split,
                rows=rows,
                seed=seed,
                modes=modes,
                load=load,
            )
        )
    c = pd.concat(frames, ignore_index=True)
    cols = ["impulse", "angular_impulse", "linear", "angular", "relative", "hip"]
    assert not c[cols].isna().any().any()
    c.groupby(["mode", "kind"])[cols].median().to_csv(OUT / f"{name}_physical_kind.csv")
    c.groupby("mode")[cols].median().to_csv(OUT / f"{name}_physical.csv")
    print(
        "contacts",
        len(c) // len(modes),
        c.groupby("mode")[cols].median().round(5).to_string(),
        flush=True,
    )


if __name__ == "__main__":
    choice = json.loads((OUT / "selection.json").read_text())
    audit()
    timing()
    diagnostics("dev", MODES)
    diagnostics("holdout", choice["compare"])
