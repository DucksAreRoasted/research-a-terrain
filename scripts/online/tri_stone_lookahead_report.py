"""Summarize paired stone support and identical-state visual responses."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def responses(a, b, deadline):
    x, y = [z["scan"].reshape(len(z["scan"]), len(deadline), 2, 51) for z in (a, b)]
    np.testing.assert_array_equal(x[..., :2], y[..., :2])
    delta = np.abs(x[..., 2:] - y[..., 2:]).max((-1, -2))
    change = np.abs(a["target"] - b["target"]).max(-1)
    tick = np.arange(len(x))[:, None]
    pre = tick * 20 < deadline[None, :]
    if not np.isfinite(deadline).all() or not (deadline <= len(x) * 20).all():
        raise ValueError("Incomplete reference")

    def first(mask):
        return np.where(pre & mask, tick * 20, np.inf).min(0)

    return pd.DataFrame(
        {
            "trial": np.arange(len(deadline)),
            "deadline_ms": deadline,
            "grid_ms": first(delta > 1e-4),
            "action_ms": first(change > 0.001),
            "large_ms": first(change > 0.01),
            "peak_rad": np.where(pre, change, 0).max(0),
            "frames": ((change > 0.001) & pre).sum(0),
        }
    )


def report(src, out):
    out.mkdir(parents=True, exist_ok=True)
    d = pd.concat(
        [pd.read_csv(src / f"physical{i}.csv") for i in range(2)], ignore_index=True
    )
    assert len(d) == 144 and not d.duplicated(["rep", "r2", "r3", "trial"]).any()
    d.to_csv(out / "physical.csv", index=False)
    for j in range(1, 5):
        d[f"reach{j}"] = d[f"t{j}_ms"].notna()
        d[f"both{j}"] = d[f"held{j}"] == 2
        d[f"any{j}"] = d[f"held{j}"] > 0
    cols = [
        "both1",
        "reach2",
        "both2",
        "reach3",
        "any3",
        "both3",
        "reach4",
        "pass_route",
    ]
    summary = d.groupby(["r2", "r3", "rep"])[cols].sum()
    print(summary.to_string())
    summary.to_csv(out / "summary.csv")
    ref = d.query("rep==0 and r2==0 and r3==0").sort_values("trial")
    rows = []
    for row in [2, 3]:
        for other in [0, -10]:

            def read(v, row=row, other=other):
                a, b = (v, other) if row == 2 else (other, v)
                with np.load(src / f"vision{a}_{b}.npz") as z:
                    return dict(z)

            a, b = read(0), read(-10)
            for j in [1, 2, 0]:
                r = responses(
                    a,
                    b,
                    ref[f"t{j}_ms"].to_numpy()
                    if j
                    else np.full(len(ref), len(a["scan"]) * 20),
                )
                rows.append(r.assign(row_changed=row, other_cm=other, before=j))
    r = pd.concat(rows).replace(np.inf, np.nan)
    r.to_csv(out / "responses.csv", index=False)
    print(
        r.groupby(["row_changed", "other_cm", "before"])
        .agg(
            {
                "grid_ms": ["count", "min", "max"],
                "action_ms": ["count", "min", "max"],
                "large_ms": "count",
                "peak_rad": "median",
                "frames": "median",
            }
        )
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.src, args.out)
