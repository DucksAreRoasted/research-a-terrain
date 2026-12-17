"""Report paired M8 results, preserving each map as one resampling unit."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def report(folder):
    d = pd.concat(
        [pd.read_csv(p) for p in sorted(folder.glob("????.csv"))], ignore_index=True
    )
    assert not d.duplicated(["seed", "lane"]).any()
    assert d.groupby(["seed", "kind"]).size().eq(24).all()
    assert d.groupby("seed").size().eq(144).all()
    models = ["base", "m8"] + [key for key in ("teacher", "distilled") if key in d]
    cols = {}
    for k in models:
        assert not (d[k] & d[k + "_fail"]).any()
        d[k + "_timeout"] = ~(d[k] | d[k + "_fail"])
        cols.update({k: "sum", k + "_fail": "sum", k + "_timeout": "sum"})
        for key in ("forward", "lateral", "yaw"):
            if k + "_" + key in d:
                cols[k + "_" + key] = "mean"
    result = d.groupby("kind").agg(cols)
    result.loc["total"] = [getattr(d[k], method)() for k, method in cols.items()]
    result.to_csv(folder / "summary.csv")
    print(result[models].to_string(), len(d))
    print(result.loc["total"].round(5).to_dict())
    pairs = [("m8", k) for k in models if k != "m8"]
    if "distilled" in models:
        pairs.append(("distilled", "base"))
        if "teacher" in models:
            pairs.extend([("distilled", "teacher"), ("teacher", "base")])
    for candidate, k in pairs:
        gain = d[candidate].astype(int) - d[k].astype(int)
        permap = gain.groupby(d.seed).mean().to_numpy()
        boot = np.random.default_rng(800).choice(permap, (20000, len(permap))).mean(1)
        print(
            candidate,
            "vs",
            k,
            "wins/losses",
            int((gain > 0).sum()),
            int((gain < 0).sum()),
            "paired points and map bootstrap",
            np.round(
                np.array([gain.mean(), *np.quantile(boot, [0.025, 0.975])]) * 100, 2
            ),
        )
    return result


if __name__ == "__main__":
    report(Path(sys.argv[1]))
