"""Offline benefit calibration. Fit only on pilot branches, evaluate edited layouts separately."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.online.tri_analyze import save

EPS = 0.005


def load(folder):
    with (folder / "branches.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        if r["mode"] != "sham":
            groups.setdefault((r["case"], r["trial"]), []).append(r)
    return groups


def matrix(rows):
    # No measured pose, real termination, rewards or layout IDs in these inputs.
    fields = (
        "wm_gain",
        "model",
        "wm_contact_changes",
        "wm_peak_foot_speed",
        "wm_min_height",
        "wm_ends",
        "air",
    )
    return np.array(
        [
            [float(r[k]) for k in fields]
            + [float(r["mode"] == m) for m in ("left+", "left-", "right+", "right-")]
            for r in rows
        ]
    )


def fit(train):
    x = matrix(train)
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-6] = 1.0
    x = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    # L2-regularized logistic regression on material improvement; two ridge baselines.
    y = np.array([float(r["real_gain"]) > EPS for r in train])
    reg = np.eye(x.shape[1]) * 10.0
    reg[0, 0] = 0
    w = np.zeros(x.shape[1])
    for _ in range(16):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = x.T @ (x * (p * (1 - p))[:, None]) + reg
        w -= np.linalg.solve(h, x.T @ (p - y) + reg @ w)
    alive = np.array([r["feet_mm"] != "" for r in train])
    a = x[alive]
    foot = np.linalg.solve(
        a.T @ a + reg,
        a.T @ np.array([float(r["feet_mm"]) for r in train if r["feet_mm"] != ""]),
    )
    delta = np.array([abs(float(r["wm_gain"]) - float(r["real_gain"])) for r in train])
    err = np.linalg.solve(x.T @ x + reg, x.T @ delta)
    return mean, scale, w, foot, err


def scores(model, rows):
    mean, scale, w, foot, err = model
    x = np.column_stack((np.ones(len(rows)), (matrix(rows) - mean) / scale))
    return 1 / (1 + np.exp(-np.clip(x @ w, -30, 30))), x @ foot, np.maximum(0, x @ err)


def evaluate(pilot, test):
    meta, other = [
        json.loads((folder / "protocol.json").read_text()) for folder in (pilot, test)
    ]
    if meta["sha256"] != other["sha256"] or meta["seed"] == other["seed"]:
        raise ValueError("Use same checkpoint and separate evaluation seed")
    train = [
        r for group in load(pilot).values() for r in group if r["mode"] != "normal"
    ]
    model = fit(train)
    np.savez(
        test / "gate.npz",
        mean=model[0],
        scale=model[1],
        logit=model[2],
        foot=model[3],
        error=model[4],
    )
    decisions = []
    known = list(meta["cases"].values())
    for (case, trial), rows in load(test).items():
        if other["cases"][case] in known:
            continue
        if rows[0]["mode"] != "normal" or len(rows) != 5:
            raise ValueError("Invalid candidate set")
        p, foot, error = scores(model, rows)
        g = np.array([float(r["wm_gain"]) for r in rows])
        valid = np.array([r["air"] == "0" and r["wm_ends"] == "0" for r in rows])
        safe = np.where(valid & (p >= 0.5), g - error, -np.inf)
        safe[0] = 0.0
        j = int(g.argmax())
        for rule, i in {
            "ungated": j,
            "screen": int(np.where(valid, g, 0.0).argmax()),
            "confidence": int(safe.argmax()),
        }.items():
            decisions.append(
                {
                    "case": case,
                    "trial": trial,
                    "rule": rule,
                    "choice": rows[i]["mode"],
                    "wm_gain": g[i],
                    "real_gain": float(rows[i]["real_gain"]),
                    "predicted_p": p[i],
                    "predicted_foot": foot[i],
                    "screened": int(not valid[j]),
                }
            )
    save(test / "gate.csv", decisions)
    for rule in ("ungated", "screen", "confidence"):
        a = [r for r in decisions if r["rule"] == rule]
        print(
            rule,
            len(a),
            "chosen",
            sum(r["choice"] != "normal" for r in a),
            "positive",
            sum(r["real_gain"] > EPS for r in a),
            "negative",
            sum(r["real_gain"] < -EPS for r in a),
            "mean",
            np.mean([r["real_gain"] for r in a]),
        )
    # Same coverage for all ranking rules on the very same model-selected cases.
    a = [r for r in decisions if r["rule"] == "ungated" and r["choice"] != "normal"]
    if not a:
        return
    for field in ("wm_gain", "predicted_p", "predicted_foot"):
        top = sorted(a, key=lambda r: r[field], reverse=field != "predicted_foot")[
            : max(len(a) // 2, 1)
        ]
        print(
            "top half",
            field,
            len(top),
            sum(r["real_gain"] > EPS for r in top),
            sum(r["real_gain"] < -EPS for r in top),
            np.mean([r["real_gain"] for r in top]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    evaluate(args.pilot, args.test)
