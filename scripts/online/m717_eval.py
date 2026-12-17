"""Evaluate a short physics preview and isolate the contribution of the learned tail."""

from pathlib import Path

import numpy as np
import pandas as pd
from m714_report import feasible
from m716_rank import auc

ROOT = Path("results/btp/m716")


def choose(x):
    # Rank by predicted feasibility, then time until failure, then worst tilt/termination.
    valid = np.cumsum(x[..., 9], 0) == 0
    safe = valid[-1] if len(x) < 100 else feasible(x)
    risk = np.maximum(x[..., 10], np.clip(1 - x[..., 6], 0, 1))
    peak = np.where(valid, risk, 0).max(0)
    value = safe.astype(float) + 0.5 * valid.mean(0) - 0.001 * peak
    # Keep the nominal action when the forecast already meets the full criterion.
    pick = np.where(safe[:, 0], 0, value.argmax(1))
    return value, pick


def report(folder, seeds, name, preview=35):
    rows = []
    for seed in seeds:
        d = pd.read_csv(folder / f"roots_{seed}.csv")
        v = np.load(folder / f"preview{preview}_{seed}.npy")[:, :, 1, :9]
        x = np.load(folder / f"traces_{seed}.npy")[:, :, :, 1, :9]
        y = feasible(x[:, 0])
        d["base"] = y[:, 0].astype(int)
        d["uniform"] = y.mean(1)
        d["pulse"] = y[:, 1:].mean(1)
        d["best"] = y.max(1).astype(int)
        for mode, a in [("wm", x[:, 1]), ("prefix", v[:preview]), ("hybrid", v)]:
            value, pick = choose(a)
            d[mode + "_auc"] = auc(value, y)
            d[mode + "_pick"] = pick
            d[mode] = y[np.arange(len(d)), pick].astype(int)
            if mode == "prefix":
                continue
            ok = feasible(a)
            d[mode + "_fp"] = (ok & ~y).sum(1)
            d[mode + "_fn"] = (~ok & y).sum(1)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(folder / f"{name}_preview.csv", index=False)
    cols = ["base", "wm", "prefix", "hybrid", "uniform", "pulse", "best"]
    print(name, d[cols].sum().round(2).to_dict())
    print(d.groupby("seed")[cols].sum().round(2))
    print(d.filter(regex="_auc").mean(), d.filter(regex="_(fp|fn)$").sum())
    return d


if __name__ == "__main__":
    report(ROOT, range(7171, 7175), "hard")
    report(ROOT, range(7181, 7184), "early")
