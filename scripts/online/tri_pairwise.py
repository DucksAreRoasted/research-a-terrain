"""Exploratory within-fork pulse ranking, preserving the original intervention mask."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.online.tri_calibrate import FEATURES, KEY, design


def groups(df):
    d = df.sort_values(KEY + ["pulse"]).reset_index(drop=True)
    if (
        not np.array_equal(d.pulse, np.tile(np.arange(1, 5), len(d) // 4))
        or not (d.groupby(KEY).size() == 4).all()
    ):
        raise ValueError("Expected four unique pulses per fork")
    x = design(d, FEATURES).reshape(-1, 4, 2 * len(FEATURES))
    return d.iloc[::4][KEY].reset_index(drop=True), x, d.real.to_numpy().reshape(-1, 4)


def fit_pairs(x, y):
    # Antisymmetric probability P(a>b). One unordered pair per comparison.
    i, j = np.triu_indices(4, 1)
    diff = y[:, i] - y[:, j]
    keep = abs(diff) > 0.005
    design_matrix = (x[:, i] - x[:, j])[keep]
    label = (diff[keep] > 0).astype(float)
    if not len(label):
        raise ValueError("No informative comparisons")
    scale = np.maximum(np.sqrt((design_matrix**2).mean(0)), 1e-6)
    a = design_matrix / scale
    w = np.zeros(a.shape[1])
    reg = np.eye(len(w)) * 100.0
    for _ in range(16):
        p = expit(a @ w)
        w -= np.linalg.solve(
            a.T @ ((p * (1 - p))[:, None] * a) + reg, a.T @ (p - label) + reg @ w
        )
    return w / scale


def rank(x, weights):
    raw = x[:, :, 0]
    best = raw.argmax(1)
    idx = np.arange(len(x))
    score = x @ weights
    challenger = score.argmax(1)
    prob = expit(score[idx, challenger] - score[idx, best])
    return raw.max(1), {
        "raw": best,
        "pairs": challenger,
        "pairs70": np.where(prob > 0.7, challenger, best),
    }


def evaluate(train, test):
    if set(train.row) & set(test.row):
        raise ValueError("Overlapping layouts")
    _, tx, ty = groups(train)
    info, x, y = groups(test)
    val, rules = rank(x, fit_pairs(tx, ty))
    rows = []
    for frac in [None, 0.25, 0.5, 0.75]:
        on = val > 0
        if frac is not None:
            on[:] = False
            on[np.argsort(-val, kind="stable")[: round(len(x) * frac)]] = True
        for name, pick in rules.items():
            rows.append(
                info.assign(
                    rule=name,
                    coverage="natural" if frac is None else str(frac),
                    selected=on.copy(),
                    changed=on & (pick != rules["raw"]),
                    choice=np.where(on, pick + 1, 0),
                    actual=on * y[np.arange(len(x)), pick],
                )
            )
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    a, b = [pd.read_csv(args.root / f"{k}.csv.gz") for k in ("train", "test")]
    cv = pd.concat(
        [evaluate(a[a.row != r], a[a.row == r]) for r in sorted(a.row.unique())]
    )
    rows = []
    for name, d in [("cv", cv), ("holdout", evaluate(a, b))]:
        for (frac, rule), g in d.groupby(["coverage", "rule"]):
            y = g[g.selected].actual
            rows.append(
                {
                    "dataset": name,
                    "coverage": frac,
                    "rule": rule,
                    "chosen": len(y),
                    "changed": g.changed.sum(),
                    "help": (y > 0.005).sum(),
                    "harm": (y < -0.005).sum(),
                    "mean": g.actual.mean(),
                    "tail10": y.nsmallest(int(np.ceil(0.1 * len(y)))).mean(),
                }
            )
    pd.DataFrame(rows).to_csv(
        args.root / "pairwise.csv", index=False, float_format="%.9f"
    )
