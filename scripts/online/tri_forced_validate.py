"""Retrospective event readout validation on a new seed, preserving the five-step delay."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_forced_report import landing_rows, metrics, valid_prefix


def encode(trigger):
    # Store step and foot as 2*t+side. Tie break by foot index.
    z = trigger.reshape(len(trigger), -1)
    return np.where(z.any(1), z.argmax(1), -1)


def first_events(before, p, missing, observed):
    on = (1 - before) * p
    rules = {
        "binary": (before < 0.5) & (p >= 0.5) & (missing > 0.3),
        "separate": (on > 0.3) & (missing > 0.3),
    }
    product = on * missing
    for i in range(5, 31):
        rules[f"product_{i:02}"] = product > i / 100
    return {k: encode(v & observed[..., None]) for k, v in rules.items()}


def summary(frame, arm):
    a = frame.physical.to_numpy()
    b = frame[arm].to_numpy()
    yes = a >= 0
    pred = b >= 0
    near = yes & pred & (a % 2 == b % 2) & (abs(a // 2 - b // 2) <= 2)

    def unique(mask):
        return len(
            set(
                zip(
                    frame.world[mask],
                    frame.tick[mask] + a[mask] // 2,
                    a[mask] % 2,
                    strict=True,
                )
            )
        )

    return {
        "arm": arm,
        "n": len(a),
        "positive": yes.sum(),
        "predicted": pred.sum(),
        "both": (yes & pred).sum(),
        "match": near.sum(),
        "wrong": pred.sum() - near.sum(),
        "missed": yes.sum() - near.sum(),
        "unique": unique(yes),
        "unique_match": unique(near),
        "f1": 2 * near.sum() / max(1, yes.sum() + pred.sum()),
    }


def evaluate(folder, seed, out):
    with np.load(folder / f"{seed}.npz") as f:
        d = {
            k: f[k]
            for k in (
                "draws",
                "episode",
                "fallen",
                "step",
                "impulse_velocity",
                "contact",
                "next_contact",
                "load",
                "solver",
                "families",
                "tile",
            )
        }
    _, t, e = d["draws"].reshape(-1, 3).T
    idx = t[:, None] + np.arange(32)
    w = e[:, None]
    valid = valid_prefix(
        d["episode"][idx, w], d["fallen"][idx, w], d["impulse_velocity"][idx, w].any(-1)
    )
    with np.load(folder / "forced.npz") as z:
        np.testing.assert_array_equal(d["draws"].reshape(-1, 3), z["draws"])
        real = z["real"][idx, w]
        one = z["one"][idx, w]
        roll = z["recursive"]
    before = d["contact"][idx, w].astype(float)
    physical = encode(
        ((1 - before[:, :27]) * real[:, :27, :, 0] * real[:, :27, :, 1] > 0.3)
        & valid[:, 5:, None]
    )
    prev = np.concatenate(
        [before[:, :1].astype(np.float32), roll[:, :26, :, 0]], axis=1
    )
    rules = first_events(prev, roll[:, :27, :, 0], roll[:, :27, :, 1], valid[:, 5:])
    log = pd.DataFrame(
        {
            "tick": t,
            "world": e,
            "physical": physical,
            "family": d["families"][d["tile"][t, e]],
            **rules,
        }
    )
    if seed == 1111:
        land = landing_rows(d, real, one, roll, t, e, valid)
        land["offset"] = (land.lead - 16).abs()
        land = land.sort_values(["offset", "draw"]).drop_duplicates(
            ["world", "tick", "foot"]
        )
        land["family"] = log.family.to_numpy()[land.draw]
        land.to_csv(
            out / "validation_landings.csv.gz",
            index=False,
            float_format="%.7f",
            compression={"method": "gzip", "mtime": 0},
        )
        data = [
            {"subset": label, **metrics(g)}
            for label, g in [("all", land), ("risk", land[land.risk])]
        ]
        pd.DataFrame(data).to_csv(
            out / "validation_slip.csv", index=False, float_format="%.9f"
        )
    return log, list(rules)


def run(root, out):
    dev, arms = evaluate(root, 1010, out)
    table = pd.DataFrame([summary(dev, a) for a in arms])
    table.to_csv(out / "thresholds.csv", index=False, float_format="%.8f")
    products = table[table.arm.str.startswith("product")]
    best = products.loc[products.f1.idxmax(), "arm"]
    print("frozen product", best, flush=True)
    test, _ = evaluate(root / "validation", 1111, out)
    counts = []
    for split in ["", "validation_"]:
        land = pd.read_csv(out / f"{split}landings.csv.gz").drop_duplicates(
            ["world", "tick", "foot"]
        )
        for fam, g in [("all", land), *land.groupby("family")]:
            k = int(g.risk.sum())
            for rule, keep in [
                ("risk", g[g.risk]),
                ("cost", g.nlargest(k, "forced_cost")),
                ("top10pct", g.nlargest(len(g) // 10, "forced_cost")),
            ]:
                counts.append(
                    {
                        "split": split or "development",
                        "family": fam,
                        "rule": rule,
                        "n": len(g),
                        "selected": len(keep),
                        "gt10": (g.slip_mm > 10).sum(),
                        "gt20": (g.slip_mm > 20).sum(),
                        "found10": (keep.slip_mm > 10).sum(),
                        "found20": (keep.slip_mm > 20).sum(),
                    }
                )
    pd.DataFrame(counts).to_csv(out / "slip_coverage.csv", index=False)
    rows = []
    for arm in ["product_30", "binary", "separate", best]:
        rows.append({"family": "all", **summary(test, arm)})
        for family, g in test.groupby("family"):
            rows.append({"family": family, **summary(g, arm)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation.csv", index=False, float_format="%.8f")
    test[
        [
            "world",
            "tick",
            "family",
            "physical",
            "product_30",
            "binary",
            "separate",
            best,
        ]
    ].to_csv(
        out / "validation_windows.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(table[table.family == "all"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
