"""P33. Pair each visual intervention with the exact physical layout and start."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["rep", "r2", "r3", "trial"]
METRICS = [
    "both1",
    "reach2",
    "both2",
    "reach3",
    "support3",
    "both3",
    "reach4",
    "pass_route",
]


def paired(d):
    if d.duplicated([*KEY, "mode"]).any():
        raise ValueError("Duplicate branch")
    data = []
    for metric in METRICS:
        p = d.pivot(index=KEY, columns="mode", values=metric)
        if (
            set(p.columns) != {"correct", "early", "late", "repeat"}
            or p.isna().any().any()
        ):
            raise ValueError("Incomplete pairing")
        for mode in ["early", "late", "repeat"]:
            a, b = p.correct, p[mode]
            data.append(
                {
                    "metric": metric,
                    "mode": mode,
                    "pairs": len(p),
                    "correct_only": int((a & ~b).sum()),
                    "other_only": int((~a & b).sum()),
                    "both": int((a & b).sum()),
                    "neither": int((~a & ~b).sum()),
                }
            )
    return pd.DataFrame(data)


def report(d, out):
    if (
        len(d) != 512
        or not d.t1_ms.between(4300, 4400, inclusive="left").all()
        or (d.t2_ms < 5400).any()
    ):
        raise ValueError("Unexpected batch size or contact outside timing design")
    for mode, lo, hi in [("early", 0, 4300), ("late", 4400, 5400)]:
        x = d[d["mode"] == mode]
        if not x.first_ms.dropna().between(lo, hi, inclusive="left").all():
            raise ValueError("Intervention timing error")
    if d.loc[d["mode"].isin(["correct", "repeat"]), "peak_rad"].ne(0).any():
        raise ValueError("Control changed")
    d = d.copy()
    d["layout"] = np.where(d.r2.isin([0, -10]), "P32", "new")
    for j in range(1, 5):
        d[f"both{j}"] = d[f"held{j}"] == 2
        d[f"reach{j}"] = d[f"t{j}_ms"].notna()
    d["support3"] = d.held3 > 0
    out.mkdir(exist_ok=True, parents=True)
    tables = []
    for label, group in [("all", d), *d.groupby("layout"), *d.groupby("r2")]:
        tables.append(paired(group).assign(group=label))
    pd.concat(tables).to_csv(out / "paired.csv", index=False)
    d.groupby(["layout", "r2", "r3", "rep", "mode"])[METRICS].sum().to_csv(
        out / "layouts.csv"
    )
    print(d.groupby(["layout", "mode"])[METRICS].sum().to_string())
    print(d.groupby(["r2", "mode"])[METRICS].sum().to_string())
    print(tables[0].to_string(index=False))
    print(
        d.groupby("mode")
        .agg(
            {
                "first_ms": ["min", "max", "count"],
                "peak_rad": "median",
                "frames": "median",
                "t1_ms": ["min", "max"],
                "t2_ms": "min",
            }
        )
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(
        pd.concat(
            [pd.read_csv(args.source / f"physical{rep}.csv") for rep in (0, 1)],
            ignore_index=True,
        ),
        args.out,
    )
