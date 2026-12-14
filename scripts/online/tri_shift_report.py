"""Score terrain-induced winner switches and the value of recomputing D8500 scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_value_phase import realized


def scores(path):
    with np.load(path) as z:

        def gain(prefix):
            a = (
                realized(z[prefix + "reward"][:32], z[prefix + "failed"][:32])
                .sum(0)
                .reshape(6, -1)
                .T
            )
            return a - a[:, :1]

        return gain("wm_"), gain("")


def switches(w0, p0, w, p):
    if not all(a.shape == w.shape and a.shape[1] == 6 for a in (w0, p0, w, p)):
        raise ValueError("Six candidate columns required")
    i = np.arange(len(w))
    a, b, u, v = [x[:, :5].argmax(1) for x in (w0, w, p0, p)]
    old = p[i, a]
    new = p[i, b]
    dw = w[:, 1:5] - w0[:, 1:5]
    dp = p[:, 1:5] - p0[:, 1:5]
    return pd.DataFrame(
        {
            "old": a,
            "new": b,
            "oracle0": u,
            "oracle": v,
            "changed": a != b,
            "true_change": u != v,
            "need": p[i, v] - p[i, u],
            "exact": b == v,
            "pred_delta": w[i, b] - w[i, a],
            "real_delta": new - old,
            "frozen": old,
            "updated": new,
            "best": p[i, v],
            "sham": abs(p[:, 5]),
            "sham0": abs(p0[:, 5]),
            "wm_response": abs(dw).mean(1),
            "response": abs(dp).mean(1),
            "mae": abs(dw - dp).mean(1),
        }
    )


def records(root, original):
    maps = pd.read_csv(root / "maps.csv")
    for split in ["dev", "test"]:
        for run in ["first", "repeat", "closed"]:

            def read(cm, run=run, split=split):
                if run == "closed":
                    name = {0: "center", -2: "near", 2: "far"}[cm]
                    return scores(original / split / f"{name}.npz")
                return scores(root / f"{split}_{cm}_{int(run == 'repeat')}.npz")

            w0, p0 = read(0)
            for cm in [-2, 2] if run == "closed" else [-2, 2, -1, 1]:
                w, p = read(cm)
                d = switches(w0, p0, w, p)
                d["tile"] = d.index % 6
                d["trial"] = d.index // 6
                d["split"] = split
                d["cm"] = cm
                d["run"] = run
                yield d.merge(
                    maps, on=["split", "tile", "cm"], validate="m:1", how="left"
                )


def summarize(d):
    for (split, run), x in d.groupby(["split", "run"]):
        for group, m in [
            ("all", x),
            ("two_cm", x[x.cm.abs() == 2]),
            ("stairs", x[x.tile < 2]),
            ("boxes", x[x.tile >= 2]),
            ("unchanged_grid", x[x.nodes == 0]),
            ("changed_grid", x[x.nodes > 0]),
            *x.groupby("cm"),
        ]:
            if m.empty:
                continue
            need = m.need > 0.005
            yield {
                "split": split,
                "run": run,
                "group": group,
                "n": len(m),
                "changed": m.changed.sum(),
                "true_change": m.true_change.sum(),
                "need": need.sum(),
                "detected": (need & m.changed).sum(),
                "hit": (need & m.changed & m.exact).sum(),
                "better": (m.real_delta > 0.005).sum(),
                "worse": (m.real_delta < -0.005).sum(),
                "exact": m.exact.sum(),
                "sham95": m.sham.quantile(0.95),
                "sham_large": (m.sham > 0.005).sum(),
                **{
                    k: m[k].mean()
                    for k in [
                        "frozen",
                        "updated",
                        "best",
                        "pred_delta",
                        "real_delta",
                        "wm_response",
                        "response",
                        "mae",
                    ]
                },
            }


def reliable(d):
    keys = ["split", "tile", "trial", "cm"]
    pair = d[d.run == "first"].merge(
        d[d.run == "repeat"], on=keys, suffixes=("", "_r"), validate="1:1"
    )
    if len(pair) != len(d[d.run == "first"]):
        raise ValueError("Unpaired repeat")
    np.testing.assert_array_equal(pair.old, pair.old_r)
    np.testing.assert_array_equal(pair.new, pair.new_r)
    for split, x in pair.groupby("split"):
        for tol in [0.005, 0.02]:
            stable = (
                (x.oracle0 == x.oracle0_r)
                & (x.oracle == x.oracle_r)
                & (x.sham <= tol)
                & (x.sham_r <= tol)
                & (x.sham0 <= tol)
                & (x.sham0_r <= tol)
            )
            need = (x.need > tol) & (x.need_r > tol)
            right = x.old == x.oracle0
            for name, keep in [
                ("stable", stable),
                ("correct", stable & right),
                ("required", stable & right & need),
                ("unnecessary", stable & right & (x.need <= tol) & (x.need_r <= tol)),
            ]:
                g = x[keep]
                yield {
                    "split": split,
                    "tol": tol,
                    "group": name,
                    "n": len(g),
                    "changed": g.changed.sum(),
                    "exact": g.exact.sum(),
                    "both_better": (
                        (g.real_delta > tol) & (g.real_delta_r > tol)
                    ).sum(),
                    "both_worse": (
                        (g.real_delta < -tol) & (g.real_delta_r < -tol)
                    ).sum(),
                    "predicted": g.pred_delta.mean(),
                    "actual": (g.real_delta + g.real_delta_r).mean() / 2,
                }


def run(root, original, out):
    out.mkdir(exist_ok=True, parents=True)
    d = pd.concat(records(root, original), ignore_index=True)
    if d.nodes.isna().any():
        raise ValueError("Missing map validation")
    pd.DataFrame(reliable(d)).to_csv(
        out / "stable.csv", index=False, float_format="%.10g"
    )
    d.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(summarize(d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "original", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.original, args.out)
