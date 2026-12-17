"""Paired outcome counts. Bootstrap lanes within each fixed map, not timings."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/btp/m718")


def bounds(d, diff):
    rng = np.random.default_rng(718)
    v = diff.groupby([d.seed, d.lane]).sum()
    groups = [g.to_numpy() for _, g in v.groupby(level=0)]
    return np.quantile(
        sum(rng.choice(g, (10000, len(g))).sum(1) for g in groups), [0.025, 0.975]
    )


if __name__ == "__main__":
    w = pd.read_csv(ROOT / "windows.csv")
    g = w[w.split == "hard"]
    for k in ["student", "gated", "teacher"]:
        print(
            k,
            "vs random",
            bounds(g, g[k] - g.random),
            "vs base",
            bounds(g, g[k] - g.base),
        )
    a = pd.read_csv(ROOT / "routes.csv")
    b = pd.read_csv(ROOT / "repeat.csv")
    assert a[["seed", "lane", "kind"]].equals(b[["seed", "lane", "kind"]])
    cols = [
        "passed_base",
        "passed_student",
        "fail_base",
        "fail_student",
        "timeout_base",
        "timeout_student",
        "pulses",
    ]
    print(b.groupby("kind")[cols].sum().to_string())
    print(b[cols].sum())
    x = a.passed_student.astype(int) - a.passed_base.astype(int)
    y = b.passed_student.astype(int) - b.passed_base.astype(int)
    print(pd.crosstab(x, y))
    print(
        "change pp", 100 * (x + y).mean() / 2, "bounds", bounds(a, x + y) * 50 / len(a)
    )
    print(
        "flips",
        (a.passed_base != b.passed_base).sum(),
        (a.passed_student != b.passed_student).sum(),
    )
    out = pd.concat([a, b]).groupby("kind")[cols].sum()
    out.to_csv(ROOT / "both.csv")
    print(out.to_string())
