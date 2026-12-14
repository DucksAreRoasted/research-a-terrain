"""Validate the P21 x4 rule against unshifted, random-phase and frozen-choice controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_origin_report import SETS, sensitivity
from scripts.online.tri_resolution_report import gains
from scripts.online.tri_shift_report import reliable, scores, switches


def cache(root, out):
    bundle = {}
    for s in ["A", "B"]:
        meta = json.loads((root / s / "protocol.json").read_text())
        good = np.array(meta["eligible"])
        if not good.any() or min(np.array(meta["clearance"])[good]) <= 0.01:
            raise ValueError("Invalid eligibility")
        (out / f"{s}.json").write_text(json.dumps(meta, indent=2) + "\n")
        bundle[s + "_index"] = np.flatnonzero(good)
        for cm in [0, -2, 2, -1, 1]:
            key = f"{s}_{cm}"
            a = gains(root / "scores" / f"{key}.npz", SETS["x4"])
            bundle[key + "_q"] = np.stack([a[name][good] for name in SETS["x4"]])
            for repeat in [0, 1]:
                w, p = scores(root / "physical" / f"{key}_{repeat}.npz")
                np.testing.assert_allclose(w[good], a["base"][good], rtol=0, atol=2e-5)
                bundle[f"{key}_{repeat}"] = p[good]
    np.savez_compressed(out / "returns.npz", **bundle)


def comparisons(q0, p0, q, p):
    if q.shape != (4, len(p), 6) or q0.shape != q.shape:
        raise ValueError("Expected four origins and six branches")
    d = sensitivity(q, p)
    x = switches(q0.mean(0), p0, q.mean(0), p)
    b = switches(q0[0], p0, q[0], p)
    np.testing.assert_allclose(d.mean_score, x.updated)
    np.testing.assert_allclose(d.baseline, b.updated)
    x["raw"] = d.baseline
    x["raw_frozen"] = b.frozen
    x["random"] = d.avg_single
    x["disagree"] = ~d.unanimous
    x["raw_exact"] = b.exact
    x["raw_mae"] = b.mae
    return x


def records(data):
    for s in ["A", "B"]:
        i = data[s + "_index"]
        for repeat in [0, 1]:
            for cm in [0, -2, 2, -1, 1]:
                k = f"{s}_{cm}"
                x = comparisons(
                    data[f"{s}_0_q"],
                    data[f"{s}_0_{repeat}"],
                    data[k + "_q"],
                    data[f"{k}_{repeat}"],
                )
                yield x.assign(
                    tile=i % 6,
                    trial=i // 6,
                    split=s,
                    run=["first", "repeat"][repeat],
                    cm=cm,
                )


def summary(d):
    for (s, run), x in d.groupby(["split", "run"]):
        m = x[x.cm != 0]
        for group, g in [
            ("original", x[x.cm == 0]),
            ("shift", m),
            ("stairs", m[m.tile < 2]),
            ("boxes", m[m.tile >= 2]),
            *m.groupby("tile"),
        ]:
            for name in ["raw", "random", "frozen", "raw_frozen"]:
                net = g.updated - g[name]
                by = net.groupby(g.tile).agg(["sum", "size"])
                drop = (net.sum() - by["sum"]) / (len(net) - by["size"]).replace(
                    0, np.nan
                )
                yield {
                    "split": s,
                    "run": run,
                    "group": group,
                    "control": name,
                    "n": len(g),
                    "x4": g.updated.mean(),
                    "reference": g[name].mean(),
                    "difference": net.mean(),
                    "better": (net > 0.005).sum(),
                    "worse": (net < -0.005).sum(),
                    "templates_up": (by["sum"] > 0).sum(),
                    "drop_min": drop.min(),
                    "drop_max": drop.max(),
                    "disagree": g.disagree.sum(),
                    "exact": g.exact.sum(),
                    "raw_exact": g.raw_exact.sum(),
                    "mae": g.mae.mean(),
                    "raw_mae": g.raw_mae.mean(),
                }


def pooled(d):
    for run, x in d[d.cm != 0].groupby("run"):
        for group, g in [
            ("all", x),
            ("stairs", x[x.tile < 2]),
            ("boxes", x[x.tile >= 2]),
            *x.groupby("cm"),
        ]:
            for name in ["raw", "random", "frozen", "raw_frozen"]:
                diff = g.updated - g[name]
                by = diff.groupby([g.split, g.tile]).agg(["sum", "size"])
                leave = (diff.sum() - by["sum"]) / (len(diff) - by["size"])
                yield {
                    "run": run,
                    "group": group,
                    "control": name,
                    "n": len(g),
                    "x4": g.updated.mean(),
                    "reference": g[name].mean(),
                    "difference": diff.mean(),
                    "relative": diff.mean() / g[name].mean(),
                    "templates": len(by),
                    "up": (by["sum"] > 0).sum(),
                    "drop_min": leave.min(),
                    "drop_max": leave.max(),
                    "equal_template": (by["sum"] / by["size"]).mean(),
                    "mae": g.mae.mean(),
                    "raw_mae": g.raw_mae.mean(),
                    "sham95": g.sham.quantile(0.95),
                }


def report(path, out):
    with np.load(path) as f:
        d = pd.concat(records(f), ignore_index=True)
    d.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(pooled(d)).to_csv(
        out / "pooled.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(summary(d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(reliable(d[d.cm != 0])).to_csv(
        out / "stable.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source.is_dir():
        cache(args.source, args.out)
        args.source = args.out / "returns.npz"
    report(args.source, args.out)
