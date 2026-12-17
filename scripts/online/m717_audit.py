"""Separate the physical prefix from the learned tail, with paired uncertainty."""

import numpy as np
import pandas as pd
from m716_eval import interval
from m717_eval import ROOT, choose, feasible


def audit(name, h):
    d = pd.read_csv(ROOT / f"{name}_preview.csv")
    pieces = []
    for seed, g in d.groupby("seed"):
        a = np.load(ROOT / f"preview{h}_{seed}.npy")[:, :, :, :9]
        x = np.load(ROOT / f"traces_{seed}.npy")[:, :, :, :, :9]
        y = feasible(x[:, 0])
        for k, arr in [("short", a[:h]), ("full", a), ("pure", x[:, 1])]:
            score, _ = choose(arr[:, :, 1])
            g[k + "_argmax"] = y[np.arange(len(g)), 1, score.argmax(1)].astype(int)
            if k == "short":
                g["short_alive"] = (arr[..., 9].max(0) == 0)[:, 1].sum(1)
            else:
                pairs = feasible(arr)[:, :, 1:].mean(-1)
                g[k + "_diff"] = pairs[:, 1] - pairs[:, 0]
        np.testing.assert_array_equal(g.hybrid_pick, choose(a[:, :, 1])[1])
        true = y[:, :, 1:].mean(-1)
        g["diff"] = true[:, 1] - true[:, 0]
        g["any_early_fail"] = a[:h, :, 1, :, 9].max((0, 2)) > 0
        pieces.append(g)
    d = pd.concat(pieces, ignore_index=True)
    print(
        name,
        d[["short_argmax", "pure_argmax", "full_argmax", "hybrid", "any_early_fail"]]
        .sum()
        .to_dict(),
    )
    for k in ("pure_diff", "full_diff"):
        m = d["diff"] * d[k]
        print(k, (m > 0).sum(), (m < 0).sum(), ((m == 0) & d["diff"].ne(0)).sum())
    print(
        d.groupby("window" if "window" in d else "seed")[
            ["base", "wm", "short_argmax", "hybrid", "pulse", "best"]
        ]
        .sum()
        .round(2)
    )
    print(d.groupby("kind")[["wm", "short_argmax", "hybrid", "best"]].sum())
    for ref in ("wm", "pulse", "short_argmax"):
        print(ref, interval(d, "hybrid", ref))
    d.to_csv(ROOT / f"{name}_audit.csv", index=False)


if __name__ == "__main__":
    for name in ["hard45", "early45", "confirm"]:
        audit(name, 45)
