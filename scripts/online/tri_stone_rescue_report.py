"""P39. Test physical recoverability and model-selected rescue on the same landing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_stone_rank_report import concordance

KEY = ["seed", "side", "start"]
LABELS = [
    "right2",
    "right3",
    "right3only",
    "right",
    "right32",
    "third",
    "held3",
    "joint",
    "fourth",
    "passed",
]


def projection(z):
    pts = z["wm_feet"][:, :, 1, :2]
    boxes = z["top"][z["start"] % 8, 15:45, :, :2]
    m = (
        np.minimum(pts[:, :, None] - boxes.min(2), boxes.max(2) - pts[:, :, None])
        .min(-1)
        .max(-1)
    )
    conf = z["wm_contact"][:, :, 1] / (1 + np.exp(np.clip(-m / 0.02, -60, 60)))
    conf *= ~np.logical_or.accumulate(z["wm_failed"], axis=0)
    return np.minimum(conf[1:], conf[:-1]).max(0)


def roll(state):
    w, x, y, z = state[:, 3:7].T
    return np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))


def extract(path):
    with np.load(path) as f:
        z = dict(f)
    k = z["start"]
    left = z["left"]
    assert ((left == -1) | ((left >= 0) & (left + 20 <= 250))).all()
    ok = (left >= 0) & (z["prior_right"] < 0).all(1)
    t = z["steady"]
    right = t[:, 1, 1:3]
    box = z["top"][np.arange(len(left)) % 8, 22, :, :2]
    pt = z["touch_feet"][:, 0, :2]
    margin = np.minimum(pt - box.min(1), box.max(1) - pt).min(1)
    d = pd.DataFrame(
        {key: z[key] for key in [*KEY, "rep", "action", "length", "passed"]}
    )
    d["eligible"] = ok[k]
    d["left_ms"] = np.where(left[k] >= 0, left[k] * 2, np.nan)
    for key, value in {
        "margin": margin,
        "touch_vy": z["touch_state"][:, 37],
        "touch_roll": roll(z["touch_state"]),
        "touch_y": pt[:, 1],
        "touch_x": pt[:, 0],
    }.items():
        d[key] = np.where(left[k] >= 0, value[k], np.nan)
    d["vy"] = z["state"][k, 37]
    d["roll"] = roll(z["state"])[k]
    d["right_y"] = z["feet"][k, 1, 1]
    d["right2"] = right[:, 0] >= 0
    d["right3"] = right[:, 1] >= 0
    d["right3only"] = d.right3 & ~d.right2
    d["right3_ms"] = np.where(right[:, 1] >= 0, 2 * right[:, 1], np.nan)
    d["right"] = (right >= 0).any(1)
    d["right32"] = ((right >= 0) & (right + 20 <= 320)).any(1)
    d["third"] = (z["reach"][:, :, 2] >= 0).any(1)
    d["held3"] = (t[:, :, 2] >= 0).any(1)
    d["joint"] = d.right & d.third
    d["fourth"] = (z["reach"][:, :, 3] >= 0).any(1)
    d["wm"] = returns(z["wm_reward"], z["wm_failed"])
    d["cover"] = projection(z)
    for tick in (8, 16, 24):
        valid = z["length"] >= tick
        d[f"vy{tick}"] = np.where(valid, z["vel"][tick - 1, :, 1], np.nan)
        d[f"roll{tick}"] = np.where(valid, roll(z["pose"][tick - 1]), np.nan)
        d[f"rz{tick}"] = np.where(valid, z["actual_feet"][tick - 1, :, 1, 2], np.nan)
        d[f"wy{tick}"] = z["wm_feet"][tick - 1, :, 1, 1]
        d[f"wz{tick}"] = z["wm_feet"][tick - 1, :, 1, 2]
        d[f"ry{tick}"] = np.where(valid, z["actual_feet"][tick - 1, :, 1, 1], np.nan)
    return d


def matrices(d):
    if (
        d.duplicated(KEY + ["rep", "action"]).any()
        or set(d.rep) != {0, 1}
        or set(d.action) != set(range(7))
        or not d.groupby(KEY).size().eq(14).all()
    ):
        raise ValueError("Incomplete physical menu")
    if not d.groupby(KEY).eligible.nunique().eq(1).all():
        raise ValueError("Inconsistent eligibility")
    d = d[d.eligible].sort_values(KEY + ["rep", "action"])
    raw = {k: d[k].to_numpy().reshape(-1, 2, 7) for k in [*LABELS, "wm", "cover"]}
    for k in ("wm", "cover"):
        np.testing.assert_allclose(raw[k][:, 0], raw[k][:, 1], rtol=0, atol=2e-5)
    return d.iloc[::14].reset_index(drop=True), raw


def summarize(d):
    first, z = matrices(d)
    i = np.arange(len(first))
    choices = {str(k): np.full(len(i), k) for k in range(7)}
    for key in ("wm", "cover"):
        choices[key] = z[key][:, 0].argmax(1)
    table = []
    by = first[
        KEY + ["touch_vy", "touch_roll", "margin", "vy", "roll", "right_y"]
    ].copy()
    for label in LABELS:
        y = z[label].all(1).astype(int)
        b = y[:, 0]
        by[f"base_{label}"] = b
        by[f"any_{label}"] = y.max(1)
        for name, action in choices.items():
            chosen = y[i, action]
            states, pairs, acc = (
                concordance(z[name][:, 0], y)
                if name in ("wm", "cover")
                else (0, 0, np.nan)
            )
            table.append(
                {
                    "label": label,
                    "rule": name,
                    "n": len(i),
                    "success": int(chosen.sum()),
                    "gain": int((chosen > b).sum()),
                    "loss": int((chosen < b).sum()),
                    "attainable": int(y.max(1).sum()),
                    "discordant": int((z[label][:, 0] != z[label][:, 1]).sum()),
                    "informative": states,
                    "pairs": pairs,
                    "accuracy": acc,
                }
            )
    return pd.DataFrame(table), by


def fit_risk(train, test, keys):
    # Start-level probability ranking, not an action selector.
    x = train[keys].to_numpy()
    y = train["any_joint"].to_numpy(float)
    scale = np.maximum(x.std(0), 1e-6)
    a = (x - x.mean(0)) / scale
    w = np.linalg.solve(a.T @ a + len(x) * np.eye(len(keys)), a.T @ (y - y.mean()))
    return y.mean() + (test[keys].to_numpy() - x.mean(0)) / scale @ w


def risk(d):
    train = d[d.seed == 4211]
    test = d[d.seed == 4311].copy()
    specs = {
        "side_only": ["side"],
        "landing": ["side", "margin"],
        "touch": ["side", "margin", "touch_vy", "touch_roll"],
        "fork": ["side", "margin", "touch_vy", "touch_roll", "vy", "roll", "right_y"],
    }
    for name, keys in specs.items():
        for group in range(4):
            mask = test.start % 8 // 2 == group
            other = train[train.start % 8 // 2 != group]
            test.loc[mask, name] = fit_risk(other, test[mask], keys)
    test["fold"] = test.start % 8 // 2
    rows = []
    for side, g in [("all", test), *test.groupby("side")]:
        for key in specs:
            # Compare only predictions made with the same fitted coefficients.
            credit = 0.0
            pairs = 0
            for _, fold in g.groupby("fold"):
                pos = fold.loc[fold.any_joint == 1, key].to_numpy()
                neg = fold.loc[fold.any_joint == 0, key].to_numpy()
                credit += ((np.sign(pos[:, None] - neg) + 1) / 2).sum()
                pairs += len(pos) * len(neg)
            auc = credit / pairs if pairs else np.nan
            rows.append(
                {
                    "side": side,
                    "features": key,
                    "n": len(g),
                    "positives": int(g.any_joint.sum()),
                    "pairs": pairs,
                    "auc": auc,
                }
            )
    return pd.DataFrame(rows), test


def report(src, out):
    frames = []
    for seed in (4211, 4311):
        for side in (-1, 1):
            d = extract(src / str(seed) / f"side{side}.npz")
            assert len(d) == 896 and d.seed.eq(seed).all() and d.side.eq(side).all()
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(
        out / "trials.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    table, by = summarize(d)
    table.to_csv(out / "summary.csv", index=False)
    by.to_csv(out / "starts.csv", index=False)
    strata = pd.concat(
        [
            summarize(g)[0].assign(seed=s, side=t)
            for (s, t), g in d.groupby(["seed", "side"])
        ]
    )
    strata.to_csv(out / "strata.csv", index=False)
    metrics, preds = risk(by)
    metrics.to_csv(out / "risk.csv", index=False)
    preds.to_csv(out / "holdout.csv", index=False)
    timing = (
        d[d.eligible]
        .groupby(KEY + ["action"])
        .agg(
            right3=("right3", "min"),
            latest_ms=("right3_ms", "max"),
            earliest_ms=("right3_ms", "min"),
            right2=("right2", "max"),
        )
    )
    timing[timing.right3].to_csv(out / "timing.csv")
    print(table.pivot(index="rule", columns="label", values="success").to_string())
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.src, args.out)
