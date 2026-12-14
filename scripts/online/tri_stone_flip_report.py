"""P37. Strict preference changes that survive independent duplicate lanes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns


def validate(a, b):
    for k in (
        "state",
        "prev",
        "warm",
        "target",
        "start",
        "action",
        "rep",
        "release",
        "seed",
    ):
        np.testing.assert_array_equal(a[k], b[k])
    assert (a["side"], b["side"]) == (-1, 1)
    delta = np.zeros_like(a["top"])
    delta[:, 22, :, 1] = 0.26
    np.testing.assert_allclose(b["top"] - a["top"], delta, rtol=0, atol=1e-6)
    idx = np.empty((2, 64, 5), int)
    key = a["rep"] * 320 + a["start"] * 5 + a["action"]
    np.testing.assert_array_equal(np.sort(key), np.arange(640))
    idx.flat[:] = key.argsort()
    for k in ("state", "prev", "warm"):
        np.testing.assert_array_equal(
            a[k][idx],
            np.broadcast_to(
                a[k][idx[0, :, 0]][None, :, None, :], (2, 64, 5, a[k].shape[1])
            ),
        )
    np.testing.assert_array_equal(a["target"][:, idx[0]], a["target"][:, idx[1]])
    return idx


def labels(z, idx):
    held = z["steady"] >= 0
    onset = z["steady"][:, :, :3]
    data = {
        "left32": (z["local"][:, 0, 1] >= 0),
        "right_next": held[:, 1, 1:3].any(1),
        "alive80": z["length"] > 80,
        "both2": held[:, :, 1].all(1),
        "events": ((onset >= 0) & (onset + 20 <= 950)).sum((1, 2)),
        "reach3": (z["reach"][:, :, 2] >= 0).any(1),
        "both3": held[:, :, 2].all(1),
        "reach4": (z["reach"][:, :, 3] >= 0).any(1),
        "pass": z["passed"],
    }
    if z["release"] == 0:
        data = {"left32": data["left32"]}
    return {k: v[idx].astype(int) for k, v in data.items()}


def reversal(x):
    # [side, repetition, start, action]
    i, j = np.triu_indices(5, 1)
    diff = np.sign(x[..., i] - x[..., j])
    flip = diff[0] * diff[1] < 0
    repeat = flip.all(0) & (diff[0, 0] == diff[0, 1])
    # The fixed -/+ 0.12 pair is the final column.
    return {
        "pairs_first": int(flip[0].sum()),
        "pairs_repeat": int(flip[1].sum()),
        "pairs_stable": int(repeat.sum()),
        "starts_first": int(flip[0].any(1).sum()),
        "starts_stable": int(repeat.any(1).sum()),
        "large_pair_stable": int(repeat[:, -1].sum()),
        "large_expected": int((repeat[:, -1] & (diff[0, 0, :, -1] > 0)).sum()),
        "rep_disagree": int((x[:, 0] != x[:, 1]).sum()),
    }, repeat


def model(z, idx):
    r = returns(z["wm_reward"], z["wm_failed"])
    xy = z["wm_feet"][:, :, 0, :2]
    box = z["top"][z["start"] % 8, 22, :, :2]
    margin = np.minimum(xy - box.min(1), box.max(1) - xy).min(-1)
    valid = ~np.logical_or.accumulate(z["wm_failed"], axis=0)
    score = (
        z["wm_contact"][:, :, 0]
        * valid
        / (1 + np.exp(np.clip(-margin / 0.02, -60, 60)))
    )
    return {"wm": r[idx], "cover": np.minimum(score[:-1], score[1:]).max(0)[idx]}


def evaluate(src):
    data = []
    for side in (-1, 1):
        with np.load(src / f"side{side}.npz") as f:
            data.append(dict(f))
    idx = validate(*data)
    info = {"seed": int(data[0]["seed"]), "release": int(data[0]["release"])}
    a, b = [labels(z, idx) for z in data]
    y = {k: np.stack((a[k], b[k])) for k in a}
    scores = {}
    if info["release"]:
        m, n = [model(z, idx) for z in data]
        for k in m:
            scores[k] = np.stack((m[k], n[k]))
            np.testing.assert_allclose(
                scores[k][:, 0], scores[k][:, 1], atol=2e-5, rtol=0
            )
    raw = pd.DataFrame({k: v.ravel() for k, v in {**y, **scores}.items()})
    raw["steps"] = np.stack([z["length"][idx] for z in data]).ravel()
    raw["side"] = np.where(raw.index < 640, -1, 1)
    raw["rep"] = raw.index // 320 % 2
    raw["start"] = raw.index // 5 % 64
    raw["action"] = raw.index % 5
    decisions = {k: v[:, 0].argmax(-1) for k, v in scores.items()}
    decisions.update(
        neutral=np.zeros((2, 64), int),
        small=np.tile([[1], [2]], (1, 64)),
        large=np.tile([[3], [4]], (1, 64)),
    )
    summary = []
    selected = []
    i, j = np.triu_indices(5, 1)
    for label, x in y.items():
        stats, stable = reversal(x)
        for k, s in scores.items():
            expected = np.sign(
                x[:, 0, :, i].transpose(1, 2, 0) - x[:, 0, :, j].transpose(1, 2, 0)
            )
            pred = np.sign(s[:, 0][:, :, i] - s[:, 0][:, :, j])
            stats[k + "_both_correct"] = int(((pred == expected).all(0) & stable).sum())
        summary.append({**info, "label": label, **stats})
        for k, choice in decisions.items():
            v = np.take_along_axis(x, choice[:, None, :, None], axis=-1)[..., 0]
            for h, side in enumerate((-1, 1)):
                selected.append(
                    {
                        **info,
                        "label": label,
                        "side": side,
                        "rule": k,
                        "first": v[h, 0].sum(),
                        "repeat": v[h, 1].sum(),
                        "both": v[h].min(0).sum(),
                        "best_possible": x[h].min(0).max(1).sum(),
                    }
                )
    return raw.assign(**info), pd.DataFrame(summary), pd.DataFrame(selected)


def followup(df):
    rows = []
    sub = df[df.release > 0]
    for (seed, side), g in sub.groupby(["seed", "side"]):
        stable = g.groupby(["start", "action"])[
            ["left32", "right_next", "reach3", "reach4", "steps"]
        ].min()
        a = stable.xs(0, level="action")
        for choice in [1, 3] if side < 0 else [2, 4]:
            b = stable.xs(choice, level="action")
            both = (a.left32 == 1) & (b.left32 == 1)
            rows.append(
                {
                    "seed": seed,
                    "side": side,
                    "action": choice,
                    "left_both": both.sum(),
                    "right_neutral": a.right_next[both].sum(),
                    "right_action": b.right_next[both].sum(),
                    "third_neutral": a.reach3[both].sum(),
                    "third_action": b.reach3[both].sum(),
                    "third_lost": (a.reach3[both] > b.reach3[both]).sum(),
                    "third_gain": (a.reach3[both] < b.reach3[both]).sum(),
                    "median_steps_neutral": a.steps[both].median(),
                    "median_steps_action": b.steps[both].median(),
                }
            )
    return pd.DataFrame(rows)


def report(src, out):
    out.mkdir(exist_ok=True, parents=True)
    results = [evaluate(src / name) for name in ("pilot", "3811", "3911")]
    for name, tables in zip(
        ("trials", "reversals", "selection"), zip(*results), strict=True
    ):
        df = pd.concat(tables, ignore_index=True)
        df.to_csv(out / f"{name}.csv", index=False)
        if name == "trials":
            followup(df).to_csv(out / "followup.csv", index=False)
        if name == "reversals":
            print(df.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.src, args.out)
