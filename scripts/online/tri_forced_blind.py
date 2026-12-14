"""Choose foot, time and slip rank from recursive predictions alone on intact 32-step windows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_forced_report import auc, valid_prefix


def pick(history, contact, speed, age):
    # Three observed pre-action contact bits (old to new) then predicted states.
    sequence = np.concatenate([history, contact >= 0.5], 1)
    onset = (
        sequence[:, 3:30] & ~sequence[:, :27] & ~sequence[:, 1:28] & ~sequence[:, 2:29]
    )
    onset &= age[:, None, None] + np.arange(27)[None, :, None] >= 3
    cost = contact * speed**2
    score = sum(cost[:, k : k + 27] for k in range(1, 6))
    values = np.where(onset, score, -1).reshape(len(contact), -1)
    best = values.argmax(1)
    return np.where(onset.any((1, 2)), best, -1), values.max(1)


def evaluate(folder, seed):
    with np.load(folder / f"{seed}.npz") as f:
        d = {
            k: f[k]
            for k in (
                "draws",
                "episode",
                "step",
                "contact",
                "next_contact",
                "fallen",
                "impulse_velocity",
                "solver",
                "load",
                "families",
                "tile",
            )
        }
    with np.load(folder / "forced.npz") as f:
        np.testing.assert_array_equal(f["draws"], d["draws"].reshape(-1, 3))
        roll = f["recursive"]
    _, t, e = d["draws"].reshape(-1, 3).T
    ix = t[:, None] + np.arange(32)
    rows = e[:, None]
    valid = valid_prefix(
        d["episode"][ix, rows],
        d["fallen"][ix, rows],
        d["impulse_velocity"][ix, rows].any(-1),
    )
    past = d["contact"][t[:, None] + np.arange(-2, 1), rows]
    pred, score = pick(past, roll[..., 0], roll[..., 2], d["step"][t, e])
    # All labels below are constructed after the prediction has been fixed.
    prev = d["contact"].astype(bool)
    land = (
        ~prev
        & ~np.roll(prev, 1, axis=0)
        & ~np.roll(prev, 2, axis=0)
        & d["next_contact"].astype(bool)
        & (d["load"].mean(2) >= 20)
        & (d["step"] >= 3)[..., None]
    )
    solver = d["solver"]
    dist = np.where(solver[..., 0] >= 20, solver[..., 1], 0).sum(2, dtype=float) * 2
    future = sum(dist[ix[:, j : j + 27], rows] for j in range(1, 6))
    labels = np.where(land[ix[:, :27], rows], future, -1).reshape(len(t), -1)
    data = pd.DataFrame(
        {
            "seed": seed,
            "tick": t,
            "world": e,
            "family": d["families"][d["tile"][t, e]],
            "pred": pred,
            "score": score,
            "max_slip": labels.max(1),
        }
    )
    column = np.arange(54)
    matched = (
        (pred[:, None] >= 0)
        & (column % 2 == pred[:, None] % 2)
        & (abs(column // 2 - pred[:, None] // 2) <= 2)
    )
    data["matched_slip"] = np.where(matched, labels, -1).max(1)
    return data[valid.all(1)].drop_duplicates(["tick", "world"])


def report(d):
    selected = d.nlargest(len(d) // 10, "score")
    row = {
        "n": len(d),
        "landing": (d.max_slip >= 0).sum(),
        "pred": (d.pred >= 0).sum(),
        "matched": (d.matched_slip >= 0).sum(),
        "k": len(selected),
    }
    for threshold in [10, 20]:
        y = d.max_slip > threshold
        row[f"positive{threshold}"] = y.sum()
        row[f"auc{threshold}"] = auc(y.to_numpy(), d.score.to_numpy())
        row[f"hit{threshold}"] = (selected.max_slip > threshold).sum()
        row[f"timed{threshold}"] = (selected.matched_slip > threshold).sum()
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    records = []
    for seed, folder in [(1010, args.root), (1111, args.root / "validation")]:
        d = evaluate(folder, seed)
        d.to_csv(
            args.out / f"blind_{seed}.csv.gz",
            index=False,
            float_format="%.8f",
            compression={"method": "gzip", "mtime": 0},
        )
        for family, g in [("all", d), *d.groupby("family")]:
            records.append({"seed": seed, "family": family, **report(g)})
    table = pd.DataFrame(records)
    table.to_csv(args.out / "blind.csv", index=False, float_format="%.8f")
    print(table.to_string(index=False))
