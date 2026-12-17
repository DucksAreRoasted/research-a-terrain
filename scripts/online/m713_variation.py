"""Paired repeatability diagnostic, ignoring positions after either side stopped."""

import numpy as np
import pandas as pd
from m713_blind import BLIND
from m713_route import BANK, ROOT


def audit():
    rows = []
    for _, _, seed in BLIND:
        for tag, repeat in [("", "recheck6_"), ("distill_", "recheck711_")]:
            with (
                np.load(BANK / f"{tag}{seed}.npz") as a,
                np.load(BANK / f"{repeat}{seed}.npz") as b,
            ):
                np.testing.assert_array_equal(a["start"], b["start"])
                np.testing.assert_array_equal(a["route"], b["route"])
                valid = a["active"] & b["active"]
                dist = np.linalg.norm(a["position"] - b["position"], axis=2)
                onset = np.flatnonzero(((dist > 0) & valid).any(1))
                first = int(onset[0]) if len(onset) else 0
                for tick in sorted({first, 25, 50, 100, 200, 400}):
                    d = dist[tick, valid[tick]]
                    if len(d):
                        rows.append(
                            [
                                seed,
                                repeat,
                                tick,
                                len(d),
                                (d > 0).sum(),
                                np.median(d),
                                np.quantile(d, 0.95),
                                d.max(),
                            ]
                        )
    table = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "variant",
            "tick",
            "active",
            "different",
            "median",
            "p95",
            "max",
        ],
    )
    print(table.groupby(["seed", "variant"]).head(1))
    table.to_csv(ROOT / "variation.csv", index=False)
    d = pd.read_csv(ROOT / "repeat_pairs.csv")
    a, b, c, e = [d[k].eq("pass") for k in ("m6", "m711", "repeat6", "repeat711")]
    stable = d[(a == c) & (b == e) & (a != b)]
    stable.to_csv(ROOT / "stable_cases.csv", index=False)
    print(
        "stable wins",
        (~a & b & ~c & e).sum(),
        "stable regressions",
        (a & ~b & c & ~e).sum(),
    )
    print("pass differences across runs")
    print(
        pd.DataFrame({"first": b.astype(int) - a, "repeat": e.astype(int) - c})
        .groupby(d.kind)
        .sum()
    )


if __name__ == "__main__":
    audit()
