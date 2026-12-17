"""Paired aggregate statistics, resampling whole map seeds."""

import sys

import numpy as np
import pandas as pd
from m720_routes import ROOT


def report(tag):
    d = pd.concat(
        [pd.read_csv(p) for p in sorted(ROOT.glob(f"{tag}_????_?.csv"))],
        ignore_index=True,
    )
    d["timeout"] = ~(d.passed | d.fail)

    def summary(keys):
        return d.groupby(keys).agg(
            {
                "passed": "sum",
                "fail": "sum",
                "timeout": "sum",
                "forward": "mean",
                "lateral": "mean",
                "yaw": "mean",
                "outside": "mean",
                "ticks": "mean",
                "delta": "mean",
            }
        )

    table = summary(["kind", "model"])
    print(table.round(5).to_string(), summary("model").round(5).to_string(), sep="\n")
    table.to_csv(ROOT / f"{tag}_summary.csv")
    for name in d.model.unique():
        if name == "base":
            continue
        for key in ("passed", "fail", "timeout", "forward"):
            pair = d.pivot(
                index=["seed", "lane", "rep"], columns="model", values=key
            ).astype(float)
            assert not pair.isna().any().any()
            diff = pair[name] - pair.base
            maps = diff.groupby(level="seed").mean().to_numpy()
            boot = (
                np.random.default_rng(721).choice(maps, size=(20000, len(maps))).mean(1)
            )
            print(
                name,
                key,
                diff.mean(),
                np.quantile(boot, [0.025, 0.975]),
                "changes",
                (diff > 0).sum(),
                (diff < 0).sum(),
                "per map",
                np.round(maps, 3),
            )


if __name__ == "__main__":
    report(sys.argv[1])
