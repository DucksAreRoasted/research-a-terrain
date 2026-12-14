"""Check paired coverage and export small evidence tables for TRI."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = [
    "random_rough",
    "stairs",
    "gaps",
    "stepping_stones",
    "random_boxes",
    "slopes_ridges",
]


def courses(root):
    meta = json.loads((root / "protocol.json").read_text())
    df = pd.concat([pd.read_csv(root / f"row{row}.csv") for row in meta["rows"]])
    keys = ["row", "kind", "trial", "mode"]
    frame = df.set_index(keys)
    expect = pd.MultiIndex.from_product(
        [meta["rows"], KINDS, range(meta["repeats"]), meta["modes"]], names=keys
    )
    if not frame.index.is_unique or not frame.index.sort_values().equals(
        expect.sort_values()
    ):
        raise ValueError("Missing or duplicate pair")
    if not np.isfinite(frame.to_numpy()).all() or not frame.passed.isin([0, 1]).all():
        raise ValueError("Invalid outcome")
    outcome = frame.passed.unstack()[meta["modes"]]
    table = outcome.groupby(level="kind").sum().T[KINDS]
    table["passed"] = outcome.sum()
    table["lost"] = outcome.loc[outcome.normal == 1].eq(0).sum()
    table["gained"] = outcome.loc[outcome.normal == 0].eq(1).sum()
    table["fell"] = frame.fell.groupby(level="mode").sum()
    table["exited"] = frame.exited.groupby(level="mode").sum()
    for col in ["far_m", "mae_mps", "valid_frac"]:
        table[col] = frame[col].groupby(level="mode").mean()
    return table, outcome


def batches(root, out):
    scan = pd.read_csv(root / "scan.csv")
    scan["switch_larger"] = (scan.mask_rad > scan.height_rad).astype(int)
    scan.groupby(["batch", "case"]).agg(
        n=("trial", "size"),
        switch=("mask_rad", "mean"),
        common=("height_rad", "mean"),
        combined=("both_rad", "mean"),
        switch_frames=("mask_frames", "mean"),
        common_frames=("height_frames", "mean"),
        switch_larger=("switch_larger", "sum"),
    ).to_csv(out / "scan.csv", float_format="%.8f")
    selectors = []
    rows = []
    parts = []
    details = []
    for batch in ("pilot", "guided", "event", "terms", "event_terms"):
        data = pd.read_csv(root / batch / "bias.csv")
        if batch != "pilot":
            data = data[data.case != "base"]
        for a, b in [
            (data.bias, data.model - data.physics),
            (data.bias, data.policy32 + data.contact32 + data.rest32),
            (data.physics, data.search_real4),
            (data.model, data.search_pred4),
        ]:
            np.testing.assert_allclose(a, b, atol=1e-7)
        cols = [
            "model",
            "physics",
            "bias",
            "oracle",
            "matched",
            "fixed",
            "base_error",
            "winner_error",
            "policy32",
            "contact32",
            "rest32",
            "mm32",
            "forced_mm32",
        ]
        selectors.append(
            {"batch": batch, **data.filter(regex="^search_|^omit_").mean().to_dict()}
        )
        for case, d in [("all", data), *data.groupby("case")]:
            rows.append(
                {
                    "batch": batch,
                    "case": case,
                    "n": len(d),
                    "chosen": (d.choice != 0).sum(),
                    "help": (d.physics > 0.005).sum(),
                    "harm": (d.physics < -0.005).sum(),
                    "median_bias": d.bias.median(),
                    "sham95": d.sham.abs().quantile(0.95),
                    **d[cols].mean().to_dict(),
                }
            )
        if batch in ("terms", "event_terms"):
            for col in data.filter(regex="^wm_"):
                key = col[3:]
                w, f, r = [data[p + key].mean() for p in ("wm_", "forced_", "sim_")]
                parts.append(
                    {
                        "batch": batch,
                        "term": key,
                        "wm": w,
                        "forced": f,
                        "sim": r,
                        "bias": w - r,
                        "matched_action_bias": f - r,
                    }
                )
        for h in [1, 4, 8, 12, 16, 24, 32]:
            details.append(
                {
                    "batch": batch,
                    "h": h,
                    **{
                        k: data[k + str(h)].mean()
                        for k in [
                            "w",
                            "r",
                            "policy",
                            "contact",
                            "rest",
                            "mm",
                            "forced_mm",
                            "rad",
                            "short",
                        ]
                    },
                }
            )
    for name, records in [
        ("selectors", selectors),
        ("gains", rows),
        ("components", parts),
        ("horizon", details),
    ]:
        pd.DataFrame(records).to_csv(
            out / f"{name}.csv", index=False, float_format="%.8f"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary, paired = courses(args.root / "full")
    print(summary.round(3).to_string())
    summary.to_csv(args.out / "courses.csv", float_format="%.6f")
    paired.to_csv(args.out / "pairs.csv")
    batches(args.root, args.out)
