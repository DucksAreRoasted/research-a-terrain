"""Held-out seed: compare replay risk coverage and actual WM event flags at paired horizons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_phase_report import count_unique, fit, prepare, select


def load_forecasts(root, meta):
    events = []
    stands = []
    for stop, g in meta.groupby("stop"):
        with np.load(root / f"forecast_{stop}.npz") as z:
            np.testing.assert_array_equal(z["tick"], g.tick)
            np.testing.assert_array_equal(z["world"], g.world)
            a = z["data"]
            if a.shape != (len(g), 64, 4) or not np.isfinite(a).all():
                raise ValueError("Missing WM trace")
            events.append(a[:, :, 0].astype(bool))
            stands.append(z["stand"])
    return np.concatenate(events), np.concatenate(stands)


def stratified(meta, score, size, spread=True):
    # Match the first size uniform draws per snapshot, family by family.
    indices = []
    for _, g in meta.groupby("stop"):
        for family, count in g.iloc[:size].family.value_counts().items():
            pool = g[g.family == family]
            indices.extend(select(pool, score, count, spread))
    return np.asarray(indices, dtype=int)


def log_budget(root, out):
    _, train, target, _ = prepare(root / "707.npz")
    meta, x, y, ev = prepare(root / "909.npz")
    with np.load(root / "909.npz") as f:
        ep = f["episode"]
        ev["episode"] = ep
        ev["observable"] = (ep == np.roll(ep, -5, axis=0)) & ~np.roll(
            f["fallen"], -5, axis=0
        )
    imagined, stand = load_forecasts(root, meta)
    log = meta.assign(stand=stand)
    for horizon in (32, 64):
        hit = imagined[:, : horizon - 5]
        log[f"wm{horizon}"] = hit.any(1)
        log[f"wm_first{horizon}"] = np.where(hit.any(1), hit.argmax(1) + 1, -1)
        log[f"wm_count{horizon}"] = imagined[:, :horizon].sum(1)
        log = log.join(y[horizon].add_suffix(str(horizon)))
    log["all_draws"] = True
    print("uniform 32 step rate", imagined[:, :32].mean(), flush=True)
    groups = []
    by_family = []
    for h in [32, 64]:
        for name in ["uniform", "phase_fpm", "map", "phase_map", "all"]:
            score = (
                np.zeros(len(meta))
                if name == "uniform"
                else fit(train[name], target[h].risk_complete.to_numpy(), x[name], 109)
            )
            rules = [(name, select(meta, score, 16384 // h))]
            if name == "all":
                rules.append(("spread", select(meta, score, 16384 // h, True)))
                rules.append(("balanced", stratified(meta, score, 16384 // h)))
            if name == "uniform":
                rules.append(("all_draws", meta.index.to_numpy()))
            for rule, ids in rules:
                log[f"{rule}_{h}"] = False
                log.loc[ids, f"{rule}_{h}"] = True
                a = log.loc[ids]
                physical = a[f"trigger_complete{h}"]
                risk = a[f"risk_complete{h}"]
                wm = a[f"wm{h}"]
                same = (a[f"trigger_first{h}"] - a[f"wm_first{h}"]).abs() <= 2
                unique = count_unique(meta, ids, h, ev)
                for subset, g in [("all", a), ("moving", a[~a.stand])]:
                    rows = g.index
                    timing = (g[f"risk_first{h}"] - g[f"wm_first{h}"]).abs() <= 2
                    aligned = g[timing & risk[rows] & wm[rows]]
                    unique_aligned = len(
                        set(
                            zip(
                                aligned.world,
                                aligned.tick + aligned[f"risk_first{h}"],
                                strict=True,
                            )
                        )
                    )
                    groups.append(
                        {
                            "h": h,
                            "rule": rule,
                            "subset": subset,
                            "n": len(g),
                            "steps": h * len(g),
                            "landing": g[f"landing_complete{h}"].sum(),
                            "risk": risk[rows].sum(),
                            "unique": unique
                            if subset == "all"
                            else count_unique(meta, rows, h, ev),
                            "physical": physical[rows].sum(),
                            "wm": wm[rows].sum(),
                            "both": (physical[rows] & wm[rows]).sum(),
                            "within2": (physical[rows] & wm[rows] & same[rows]).sum(),
                            "unique_aligned": unique_aligned,
                            "risk_both": (risk[rows] & wm[rows]).sum(),
                            "wm_rate": g[f"wm_count{h}"].mean() / h,
                        }
                    )
                for family, g in a.groupby("family"):
                    by_family.append(
                        {
                            "h": h,
                            "rule": rule,
                            "family": family,
                            "n": len(g),
                            "risk": g[f"risk_complete{h}"].sum(),
                            "wm": g[f"wm{h}"].sum(),
                            "unique": count_unique(meta, g.index, h, ev),
                        }
                    )
    summary = pd.DataFrame(groups)
    summary.to_csv(out / "wm_budget.csv", index=False, float_format="%.10f")
    pd.DataFrame(by_family).to_csv(out / "wm_family.csv", index=False)
    log.to_csv(
        out / "wm_draws.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(summary[summary.subset == "all"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    log_budget(args.root, args.out)
