"""Summarize paired repeats and count false alarms on the same nominal decisions."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/btp/m719")


def report():
    d = pd.concat(
        [
            pd.read_csv(ROOT / f"route_{s}_{k}.csv")
            for k in range(2)
            for s in range(7211, 7215)
        ],
        ignore_index=True,
    )
    assert d.groupby(["seed", "lane"]).size().eq(2).all() and len(d) == 1152
    d.to_csv(ROOT / "paired.csv", index=False)
    cols = [
        "m711",
        "m718",
        "m719",
        "m711_fail",
        "m718_fail",
        "m719_fail",
        "p18",
        "p19",
        "normal",
        "false18",
        "false19",
    ]
    for key in ["kind", "repeat", "seed"]:
        agg = d.groupby(key)[cols].sum()
        for i in [18, 19]:
            agg[f"error{i}_pct"] = agg[f"false{i}"] / agg.normal * 100
        print(agg.round(3).to_string())
        agg.to_csv(ROOT / f"by_{key}.csv")
    print(d[cols].sum())
    for i in [18, 19]:
        print(
            i,
            d[f"false{i}"].sum() / d.normal.sum(),
            d[f"p{i}"].mean(),
            (d[f"p{i}"] > 0).sum(),
        )
    for k in ("m711", "m718"):
        y = d.m719.astype(int) - d[k].astype(int)
        rng = np.random.default_rng(719)
        delta = y.groupby([d.seed, d.lane]).mean()
        parts = []
        for _, g in delta.groupby(level=0):
            parts.append(rng.choice(g.to_numpy(), size=(10000, len(g))).mean(1))
        print(
            "vs",
            k,
            "won lost",
            (y > 0).sum(),
            (y < 0).sum(),
            "both",
            (delta == 1).sum(),
            (delta == -1).sum(),
            "pp",
            100 * y.mean(),
            np.quantile(np.mean(parts, 0), [0.025, 0.975]) * 100,
        )


if __name__ == "__main__":
    report()
