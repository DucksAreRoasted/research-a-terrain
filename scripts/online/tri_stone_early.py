"""P41. Paired early/late intervention and cross-fitted, within-menu ranking."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_stone_rank_report import concordance
from scripts.online.tri_stone_rescue_report import KEY

LABELS = [
    "left",
    "right",
    "third",
    "joint",
    "chain",
    "retained",
    "alive",
    "fourth",
    "passed",
]


def read(path, delay):
    with np.load(path) as f:
        z = dict(f)
    assert z["refresh"] and all(np.isfinite(v).all() for v in z.values())
    assert z["delay"] == delay
    assert z["offset"] == 10 and (z["left"] < 0).all() and (z["prior_right"] < 0).all()
    k = z["start"]
    d = pd.DataFrame({key: z[key] for key in KEY + ["action", "rep"]})
    t = z["steady"]
    left = t[:, 0, 1]
    d["left"] = left >= 0
    r = t[:, 1, 1:3]
    d["right"] = (r >= 0).any(1)
    d["third"] = (z["reach"][:, :, 2] >= 0).any(1)
    d["joint"] = d.right & d.third
    d["chain"] = d.joint & d.left & ((r >= 0) & (r > left[:, None])).any(1)
    d["alive"] = z["length"] > 79
    d["retained"] = d.joint & d.alive
    d["fourth"] = (z["reach"][:, :, 3] >= 0).any(1)
    d["passed"] = z["passed"]
    d["wm"] = returns(z["wm_reward"][:32], z["wm_failed"][:32])
    data = []
    # Freeze model features at first predicted termination.
    idx = np.arange(len(k))
    stop = np.where(z["wm_failed"].any(0), z["wm_failed"].argmax(0), 31)
    for h in (4, 8, 12, 16, 24, 32):
        j = np.minimum(stop, h - 1)
        pos = z["wm_pos"][j, idx]
        feet = z["wm_feet"][j, idx].reshape(len(k), 6)
        data.append(
            np.column_stack(
                [
                    pos - z["state"][k, :3],
                    pos - z["wm_pos"][np.maximum(0, j - 3), idx],
                    feet,
                    z["wm_contact"][j, idx],
                    returns(z["wm_reward"][:h], z["wm_failed"][:h]),
                    z["wm_failed"][:h].any(0),
                ]
            )
        )
    d = pd.concat([d, pd.DataFrame(np.column_stack(data)).add_prefix("x")], axis=1)
    return d


def paired(d):
    if (
        d.duplicated(KEY + ["rep", "action"]).any()
        or set(d.rep) != {0, 1}
        or set(d.action) != set(range(7))
        or not d.groupby(KEY).size().eq(14).all()
    ):
        raise ValueError("Incomplete menu")
    d = d.sort_values(KEY + ["rep", "action"])
    y = {k: d[k].to_numpy().reshape(-1, 2, 7).all(1).astype(int) for k in LABELS}
    cols = ["wm"] + [c for c in d if c.startswith("x")]
    raw = d[cols].to_numpy().reshape(-1, 2, 7, len(cols))
    np.testing.assert_allclose(raw[:, 0], raw[:, 1], rtol=0, atol=2e-5)
    return d.iloc[::14][KEY].reset_index(drop=True), y, raw[:, 0]


def folds(seed, group):
    for s in np.unique(seed):
        for g in np.unique(group):
            fit = (seed != s) & (group != g)
            test = (seed == s) & (group == g)
            if not fit.any() or not test.any():
                raise ValueError("Missing holdout cell")
            yield fit, test


def predict(x, y, seed, group):
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    out = np.zeros_like(y, dtype=float)
    for tr, te in folds(seed, group):
        a = x[tr].reshape(-1, x.shape[-1])
        scale = a.std(0).clip(min=1e-5)
        a = a / scale
        b = y[tr].reshape(len(a), -1)
        w = np.linalg.solve(a.T @ a + len(a) * np.eye(a.shape[1]), a.T @ b)
        out[te] = (x[te] / scale) @ w
    return out


def evaluate(first, y, raw):
    n = len(first)
    scores = {"wm": raw[:, :, 0]}
    side = first.side.to_numpy()[:, None, None]
    width = raw.shape[1]
    action = np.broadcast_to(np.eye(width), (n, width, width))
    labels = ["alive", "joint", "fourth"]
    targets = np.stack([y[l] for l in labels], -1)
    for name, x in [
        ("action", action),
        ("wm16", raw[:, :, 1:65]),
        ("wm32", raw[:, :, 1:]),
        ("blind32", raw[:, :, 1:]),
    ]:
        pred = predict(
            x if name == "blind32" else np.concatenate([x, x * side], 2),
            targets,
            first.seed.to_numpy(),
            first.start.to_numpy() % 8 // 2,
        )
        for j, label in enumerate(labels):
            scores[name + "_" + label] = pred[:, :, j]
        scores[name + "_sum"] = pred.sum(2)
    return scores


def verify_pair(a, b):
    for key in (
        "seed",
        "side",
        "state",
        "feet",
        "prev",
        "warm",
        "top",
        "plan",
        "action",
        "rep",
        "start",
    ):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    m = a["action"] == 0
    for key in ("wm_reward", "wm_pos", "wm_feet", "wm_failed", "wm_contact"):
        np.testing.assert_allclose(
            a[key][:, m], b[key][:, m], rtol=0, atol=2e-5, err_msg=key
        )
    error = np.linalg.norm(a["pose"][:, m, :3] - b["pose"][:, m, :3], axis=2)
    return {
        "seed": int(a["seed"]),
        "side": int(a["side"]),
        "max_mm15": float(error[14].max() * 1000),
        "max_mm32": float(error[-1].max() * 1000),
        "length_diff": int((a["length"][m] != b["length"][m]).sum()),
    }


def main(root):
    files = sorted(root.glob("*/side*.npz"))
    audit = []
    for p in files:
        with np.load(p) as a, np.load(p.parent / "late" / p.name) as b:
            audit.append(verify_pair(a, b))
    first, y, raw = paired(pd.concat([read(p, 0) for p in files]))
    other, old, delayed = paired(
        pd.concat([read(p.parent / "late" / p.name, 15) for p in files])
    )
    pd.testing.assert_frame_equal(first, other)
    assert len(first) == 256
    pd.DataFrame(audit).to_csv(root / "audit.csv", index=False)
    both = {k: np.column_stack([y[k], old[k][:, 1:]]) for k in LABELS}
    combined = np.concatenate([raw, delayed[:, 1:]], axis=1)
    i = np.arange(len(first))
    rows = []
    strata = []
    by = {k: first[k] for k in KEY}
    for phase, out, features in [
        ("late", old, delayed),
        ("early", y, raw),
        ("both", both, combined),
    ]:
        scores = evaluate(first, out, features)
        for label, v in out.items():
            by[f"{phase}_{label}"] = np.sum(v * (1 << np.arange(v.shape[1])), axis=1)
        choices = {str(j): np.full(len(i), j) for j in range(features.shape[1])}
        # Chosen after inspecting the early 4411 trials. Only 4511 is a check.
        choices["aligned"] = np.where(first.side.to_numpy() > 0, 1, 2)
        choices["opposed"] = 3 - choices["aligned"]
        choices.update({k: s.argmax(1) for k, s in scores.items()})
        for rule, pick in choices.items():
            by[phase + "_" + rule] = pick
            row = {"phase": phase, "rule": rule}
            for label, v in out.items():
                row[label] = v[i, pick].sum()
                if rule in scores:
                    row["rank_" + label] = concordance(scores[rule], v)[2]
            rows.append(row)
            for (seed, side), sub in first.groupby(["seed", "side"]):
                ix = sub.index.to_numpy()
                strata.append(
                    {
                        "phase": phase,
                        "rule": rule,
                        "seed": seed,
                        "side": side,
                        **{k: v[ix, pick[ix]].sum() for k, v in out.items()},
                        **{"any_" + k: v[ix].any(1).sum() for k, v in out.items()},
                    }
                )
        rows.append(
            {
                "phase": phase,
                "rule": "any",
                **{k: v.any(1).sum() for k, v in out.items()},
            }
        )
    summary = pd.DataFrame(rows)
    pd.DataFrame(strata).to_csv(root / "strata.csv", index=False)
    summary.to_csv(root / "summary.csv", index=False)
    pd.DataFrame(by).to_csv(root / "starts.csv", index=False)
    print(
        summary[["phase", "rule", *LABELS, "rank_joint"]]
        .round(3)
        .to_string(index=False)
    )
    for k in LABELS:
        a, b = old[k], y[k]
        print(
            k,
            "baseline disagreement",
            (a[:, 0] != b[:, 0]).sum(),
            "any gain/loss",
            (~a.any(1) & b.any(1)).sum(),
            (a.any(1) & ~b.any(1)).sum(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(**vars(p.parse_args()))
