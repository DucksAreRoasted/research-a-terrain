"""P28 compare decisions, calibration and equal-timing controls on P1 windows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns

ORIGINS = ["wm", "p10", "p20", "p30"]
KEY = ["row", "kind", "trial", "tick"]


def choose(bank):
    if bank.ndim != 3 or bank.shape[1:] != (4, 5) or not np.isfinite(bank).all():
        raise ValueError("Expected four predictive grids and five eligible actions")
    raw, avg = bank[:, 0], bank.mean(1)
    r, x = raw.argmax(1), avg.argmax(1)
    return {
        "raw": r,
        "x4": x,
        "raw_on_x4": np.where(x, 1 + raw[:, 1:].argmax(1), 0),
        "x4_on_raw": np.where(r, 1 + avg[:, 1:].argmax(1), 0),
        **{key: bank[:, i].argmax(1) for i, key in enumerate(ORIGINS)},
    }


def evaluate(d):
    if d.duplicated(KEY).any():
        raise ValueError("Duplicate window")

    def array(name):
        return d[[f"{name}_{i}" for i in range(5)]].to_numpy()

    bank = np.stack([array(k) for k in ORIGINS], axis=1)
    choices = choose(bank)
    y = array("physical")
    if not np.isfinite(y).all():
        raise ValueError("Missing labels")
    out = d[KEY].copy()
    i = np.arange(len(d))
    raw = bank[:, 0]
    avg = bank.mean(1)
    out["sham"] = d.physical_5
    out["best"] = y.max(1)
    for name, p in choices.items():
        out[name + "_id"] = p
        out[name] = y[i, p]
        if name in ("raw", "x4"):
            for scorer, s in [("raw", raw), ("x4", avg)]:
                out[name + "_by_" + scorer] = s[i, p] - y[i, p]
    out["random"] = out[ORIGINS].mean(axis=1)
    out["delta"] = out.x4 - out.raw
    out["mae_delta"] = out.x4_by_x4.abs() - out.raw_by_raw.abs()
    return out


def summarize(x):
    for group, a in [
        ("all", x),
        *x.groupby("kind"),
        *x.groupby("row"),
        *x.groupby("tick"),
    ]:
        by = a.groupby(["row", "kind"]).delta.agg(["count", "sum"])
        drop = (a.delta.sum() - by["sum"]) / (len(a) - by["count"]).replace(0, np.nan)
        row = {
            "group": group,
            "n": len(a),
            "changes": (a.raw_id != a.x4_id).sum(),
            "better": (a.delta > 0.005).sum(),
            "worse": (a.delta < -0.005).sum(),
            "drop_min": drop.min(),
            "drop_max": drop.max(),
            "sham_abs": a.sham.abs().mean(),
        }
        for k in [
            "raw",
            "x4",
            "random",
            "delta",
            "best",
            "raw_on_x4",
            "x4_on_raw",
            *ORIGINS,
        ]:
            row[k] = a[k].mean()
        for k in ["raw", "x4"]:
            row[k + "_active"] = (a[k + "_id"] != 0).sum()
            row[k + "_loss"] = (a[k] < -0.005).sum()
            row[k + "_tail"] = a[k].nsmallest(int(np.ceil(len(a) / 10))).mean()
            for j in ["raw", "x4"]:
                key = k + "_by_" + j
                row[key + "_mae"] = a[key].abs().mean()
                row[key + "_bias"] = a[key].mean()
        yield row


def intervals(x):
    # Same sampled terrain/difficulty groups for both differences and all repeated windows.
    a = x.groupby(["kind", "row"]).agg(
        n=("delta", "size"), delta=("delta", "sum"), mae_delta=("mae_delta", "sum")
    )
    if len(a) != 30:
        raise ValueError("Need all thirty layouts")
    v = a.to_numpy().reshape(6, 5, 3)
    idx = np.random.default_rng(2801).integers(0, 5, (10000, 6, 5))
    sums = v[np.arange(6)[None, :, None], idx].sum((1, 2))
    return np.quantile(sums[:, 1:] / sums[:, :1], [0.025, 0.975], axis=0)


def terms(root, x):
    for row, g in x.groupby("row"):
        with np.load(root / f"row{row}_150.npz") as z:
            keep = z["keep"]
            n = len(keep)
            i = np.flatnonzero(keep)
            np.testing.assert_array_equal(g.tick, z["ticks"][i])
            np.testing.assert_array_equal(g.trial, z["lanes"][i] // 6)
            a = i + n * g.raw_id.to_numpy()
            b = i + n * g.x4_id.to_numpy()
            done = z["failed"]
            t = g[KEY + ["raw_id", "x4_id", "delta"]].copy()
            for k in z.files:
                if k.startswith("real_"):
                    r = returns(z[k], done)
                    t[k] = r[b] - r[a]
            np.testing.assert_allclose(
                t.filter(regex="^real_").sum(axis=1), g.delta, atol=2e-5, rtol=0
            )
            yield t


def run(source, out, branches=None):
    out.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        d = pd.concat(
            [
                pd.read_csv(source / f"row{r}.csv", float_precision="round_trip")
                for r in [1, 3, 5, 7, 9]
            ],
            ignore_index=True,
        )
        d.to_csv(out / "candidates.csv", index=False, float_format="%.17g")
    else:
        d = pd.read_csv(source, float_precision="round_trip")
    if len(d) != 576:
        raise ValueError("Expected P1 windows")
    x = evaluate(d)
    x.to_csv(out / "decisions.csv", index=False, float_format="%.12g")
    pd.DataFrame(summarize(x)).to_csv(
        out / "summary.csv", index=False, float_format="%.12g"
    )
    ci = intervals(x)
    pd.DataFrame(ci, columns=["delta", "mae_delta"], index=["p025", "p975"]).to_csv(
        out / "intervals.csv"
    )
    if branches:
        pd.concat(terms(branches, x)).to_csv(
            out / "terms.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["source", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--branches", type=Path)
    run(**vars(p.parse_args()))
