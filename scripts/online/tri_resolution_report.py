"""Compare native and common-center D8500 counterfactual predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_shift_report import reliable, scores, switches
from scripts.online.tri_value_phase import realized

ARMS = ["base", "cm2", "cm1", "features", "contact", "reward_only"]


def gains(path, arms=ARMS):
    with np.load(path) as z:
        out = {}
        for arm in arms:
            a = realized(z[arm + "_reward"], z[arm + "_failed"]).sum(0).reshape(6, -1).T
            out[arm] = a - a[:, :1]
        return out


def anchored(center, changed, base):
    return base + (changed - center)


def records(root, ref, loader=gains):
    maps = pd.read_csv(ref / "maps.csv")
    for split in ["dev", "test"]:
        centers = loader(root / f"{split}_0.npz")
        for cm in [-2, -1, 1, 2]:
            shifts = loader(root / f"{split}_{cm}.npz")
            for repeat in [0, 1]:
                w0, p0 = scores(ref / f"{split}_0_{repeat}.npz")
                w, p = scores(ref / f"{split}_{cm}_{repeat}.npz")
                for x, y in [(centers["base"], w0), (shifts["base"], w)]:
                    np.testing.assert_allclose(x, y, rtol=0, atol=2e-5)
                for arm in centers:
                    for method in ["native", "anchored"]:
                        c, b = centers[arm], shifts[arm]
                        if method == "anchored":
                            b = anchored(c, b, w0)
                            c = w0
                        d = switches(c, p0, b, p)
                        d["tile"] = d.index % 6
                        d["trial"] = d.index // 6
                        d["gain_error"] = abs(b[:, 1:5] - p[:, 1:5]).mean(1)
                        d["split"] = split
                        d["cm"] = cm
                        d["arm"] = arm
                        d["method"] = method
                        d["run"] = ["first", "repeat"][repeat]
                        d["base_value"] = p[np.arange(len(p)), w[:, :5].argmax(1)]
                        d["delta"] = d.updated - d.base_value
                        yield d.merge(
                            maps, on=["split", "tile", "cm"], validate="m:1", how="left"
                        )


def summarize(d):
    for (split, arm, method, run), x in d.groupby(["split", "arm", "method", "run"]):
        for group, g in [
            ("all", x),
            ("stairs", x[x.tile < 2]),
            ("boxes", x[x.tile >= 2]),
            ("same", x[x.nodes == 0]),
            ("different", x[x.nodes > 0]),
        ]:
            if g.empty:
                continue
            by = g.groupby("tile").delta.agg(["sum", "size"])
            drop = (g.delta.sum() - by["sum"]) / (len(g) - by["size"]).replace(
                0, np.nan
            )
            yield {
                "split": split,
                "arm": arm,
                "method": method,
                "run": run,
                "group": group,
                "n": len(g),
                "exact": g.exact.sum(),
                "changed": g.changed.sum(),
                "better": (g.delta > 0.005).sum(),
                "worse": (g.delta < -0.005).sum(),
                "drop_min": drop.min(),
                "drop_max": drop.max(),
                **{
                    k: g[k].mean()
                    for k in [
                        "gain_error",
                        "wm_response",
                        "response",
                        "mae",
                        "updated",
                        "frozen",
                        "real_delta",
                        "delta",
                    ]
                },
            }


def run(root, ref, out, loader=gains):
    out.mkdir(exist_ok=True, parents=True)
    d = pd.concat(records(root, ref, loader), ignore_index=True)
    if d.nodes.isna().any():
        raise ValueError("Missing map records")
    d.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(summarize(d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )
    rows = []
    for (method, arm), x in d.groupby(["method", "arm"]):
        for entry in reliable(x):
            rows.append({**entry, "method": method, "arm": arm})
    pd.DataFrame(rows).to_csv(out / "stable.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "ref", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.ref, args.out)
