"""P36. Cross-layout terrain-effect predictions and within-state action choice."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_stone_horizon import compare, menu
from scripts.online.tri_stone_rank_report import concordance


def geometry(z, feet, row):
    xy = feet[..., :2] - z["origin"][None, :, None, :2]
    tile = np.arange(xy.shape[1]) % len(z["top"])
    boxes = z["top"][tile, row * 15 : (row + 1) * 15, :, :2]
    lo, hi = boxes.min(-2), boxes.max(-2)
    diff = xy[..., None, :] - (lo + hi)[None, :, None] / 2
    margin = (hi - lo)[None, :, None] / 2 - np.abs(diff)
    nearest = margin.min(-1).argmax(-1)
    choose = nearest[..., None, None]
    m = np.take_along_axis(margin, choose, axis=3).squeeze(3)
    d = np.take_along_axis(diff, choose, axis=3).squeeze(3)
    return m, d


def features(z, physical=False, force=True):
    prefix = "" if physical else "wm_"
    feet = z[prefix + "feet"]
    p = z[prefix + "pos"]
    contact = z[prefix + "contact"].astype(float)
    fail = z[prefix + "failed"][:32]
    live = ~np.logical_or.accumulate(fail, axis=0)
    fz = z["fz"].mean(2) if physical else z["wm_force"][..., 2]
    m, d = geometry(z, feet, 1)
    m3, d3 = geometry(z, feet, 2)
    proximity = 1 / (1 + np.exp(np.clip(-m.min(-1) / 0.02, -60, 60)))
    loaded = proximity * contact * live[:, :, None]
    proxy = loaded.max(2).sum(0) * 0.02
    position = (
        np.concatenate([p[:, :, None, :], feet], 2) - z["origin"][None, :, None, :]
    )
    velocity = np.diff(position, axis=0, prepend=position[:1]) / 0.02
    kin = np.concatenate(
        [position.reshape(32, len(p[0]), -1), velocity.reshape(32, len(p[0]), -1)], -1
    )
    kin = kin * live[..., None]
    pieces = [kin, contact * live[..., None]]
    # Real force is specific to the edited row; never a model input.
    if not physical and force:
        pieces.append(fz.clip(-100, 1000) * live[..., None])
    rel = (
        np.concatenate([m, d, m3, d3, loaded[..., None]], -1).reshape(32, len(p[0]), -1)
        * live[..., None]
    )

    def bins(a):
        return (
            a.reshape(4, 8, len(p[0]), -1)
            .mean(1)
            .transpose(1, 0, 2)
            .reshape(len(p[0]), -1)
        )

    k = bins(np.concatenate(pieces, -1))
    return k, np.column_stack([k, bins(rel)]), proxy


def validate(b, e):
    for k in ("state", "prev", "warm", "origin", "order", "target", "seed"):
        np.testing.assert_array_equal(b[k], e[k])
    np.testing.assert_array_equal(b["pairs"][:, 1], e["pairs"][:, 1])
    np.testing.assert_array_equal(b["pairs"][:, 0] + e["pairs"][:, 0], -10)
    mask = np.ones(150, bool)
    mask[15:30] = False
    np.testing.assert_array_equal(b["top"][:, mask], e["top"][:, mask])
    np.testing.assert_allclose(
        e["top"][:, 22, :, 1].mean(1) - b["top"][:, 22, :, 1].mean(1),
        (e["pairs"][:, 0] - b["pairs"][:, 0]) / 100,
        atol=1e-6,
    )
    for z in (b, e):
        idx = menu(z)
        np.testing.assert_array_equal(z["target"], z["wm_target"])
        np.testing.assert_array_equal(
            z["target"][:, idx[:, 0]], z["target"][:, idx[:, 5]]
        )
        length = z["valid"].sum(0)
        np.testing.assert_array_equal(
            z["valid"], np.arange(len(z["valid"]))[:, None] < length
        )
        assert (
            (z["passed"] | z["failed"])[length - 1, np.arange(len(length))]
            | (length + 265 == 1050)
        ).all()
        assert not ((z["reach"][:, :, 3] >= 0) & (z["reach"][:, :, 3] < 950)).any()


def extract(z):
    idx = menu(z)
    kin, full, proxy = features(z)
    _, physical, _ = features(z, True)
    _, noforce, _ = features(z, force=False)
    row = z["pairs"][np.arange(len(z["order"])) % len(z["pairs"])]
    held = z["steady"][:, :, :3]
    fz = z["fz"] >= 35
    duration = (fz.any(-1) * z["valid"][:32, :, None]).sum((0, 2)) * 0.002
    event = ((held >= 0) & (held + 20 <= 950)).sum((1, 2))
    vals = {
        "pre_x": z["pos"][9, :, 0],
        "pre_y": z["pos"][9, :, 1],
        "first2": np.where(z["reach"][:, :, 1] >= 0, z["reach"][:, :, 1], 1e6).min(1),
        "shift": -row[:, 0],
        "group": row[:, 1],
        "kin": kin,
        "full": full,
        "actual": physical,
        "noforce": noforce,
        "wm": returns(z["wm_reward"], z["wm_failed"]),
        "physical": returns(z["reward"], z["failed"][:32]),
        "proxy": proxy,
        "duration": duration,
        "event": event,
        "held2": (z["local"][:, :, 1] >= 0).any(1).astype(int),
        "both3": (z["steady"][:, :, 2] >= 0).all(1).astype(int),
        "reach4": (z["reach"][:, :, 3] >= 0).any(1).astype(int),
        "pass": (z["passed"] & z["valid"]).any(0).astype(int),
    }
    return {k: v[idx] for k, v in vals.items()}


def load_pair(src, seed):
    raw = []
    for name in ("base", "edit"):
        with np.load(src / str(seed) / f"{name}.npz") as f:
            raw.append(dict(f))
    validate(*raw)
    assert int(raw[0]["seed"]) == seed
    b, e = map(extract, raw)
    return {k: np.stack([b[k], e[k]]) for k in b}


def regress(x, y, test, mode):
    # [terrain, start, action, feature]; drop sham before estimating scales.
    x = x[:, :, :5].astype(float)
    y = y[:, :, :5].astype(float)

    def center(a):
        if mode == "actions":
            return a - a.mean(2, keepdims=True)
        if mode == "paired":
            return a[1] - a[0]
        if mode == "level":
            return a - a.mean(axis=(0, 1, 2), keepdims=True)
        raise ValueError(mode)

    a = center(x).reshape(-1, x.shape[-1])
    b = center(y).ravel()
    # Normalize pair differences by RMS to preserve antisymmetry.
    scale = np.maximum(np.sqrt((a * a).mean(0)), 1e-5)
    a /= scale
    coef = np.linalg.solve(a.T @ a + len(a) * np.eye(a.shape[-1]), a.T @ b)
    return (test.astype(float) - x.mean((0, 1, 2))) / scale @ coef


def predict(train, test):
    groups = test["group"][0, :, 0]
    out = {}
    for feature, mode in (
        ("kin", "paired"),
        ("full", "level"),
        ("full", "actions"),
        ("full", "paired"),
        ("actual", "paired"),
        ("noforce", "paired"),
    ):
        value = np.empty_like(test["wm"])
        for g in np.unique(groups):
            keep = train["group"][0, :, 0] != g
            sel = groups == g
            assert keep.sum() == 48 and sel.sum() == 16
            value[:, sel] = regress(
                train[feature][:, keep],
                train["event"][:, keep],
                test[feature][:, sel],
                mode,
            )
        out[feature + "_" + mode] = value
    return out


def direction(score, outcome, tol=0):
    delta = outcome[1, :, :5] - outcome[0, :, :5]
    pred = score[1, :, :5] - score[0, :, :5]
    valid = np.abs(delta) > tol
    sign = np.sign(delta) * np.sign(pred)
    per = valid.sum(1)
    good = per > 0
    acc = ((1 + sign) * 0.5 * valid).sum(1)
    positive = delta > tol
    negative = delta < -tol
    credit = (1 + sign) * 0.5
    balanced = (
        (credit[positive].mean() + credit[negative].mean()) / 2
        if positive.any() and negative.any()
        else np.nan
    )
    states, pairs, rank = concordance(pred, delta)
    return {
        "balanced": balanced,
        "interaction_states": states,
        "interaction_pairs": pairs,
        "interaction_accuracy": rank,
        "changed": int(valid.sum()),
        "positive": int((delta > tol).sum()),
        "negative": int((delta < -tol).sum()),
        "states": int(good.sum()),
        "accuracy": (acc[good] / per[good]).mean() if good.any() else np.nan,
        "pair_acc": acc.sum() / valid.sum() if good.any() else np.nan,
    }


def reversals(y):
    i, j = np.triu_indices(5, 1)
    delta = y[:, :, i].astype(float) - y[:, :, j]
    product = delta[0] * delta[1]
    return {
        "flip_pairs": int((product < 0).sum()),
        "flip_starts": int((product < 0).any(1).sum()),
        "stable_pairs": int((product > 0).sum()),
        "tied_pairs": int((product == 0).sum()),
    }


def run(src, out):
    train = load_pair(src, 3611)
    test = load_pair(src, 3711)
    out.mkdir(exist_ok=True, parents=True)
    raw = []
    effects = []
    choices = []
    flips = []
    for seed, z in [(3611, train), (3711, test)]:
        for label in ("event", "both3", "reach4"):
            flips.append({"seed": seed, "label": label, **reversals(z[label])})
        methods = {k: z[k] for k in ("wm", "proxy", "shift", "physical", "event")}
        methods["always_edit"] = np.broadcast_to(
            np.arange(2)[:, None, None], z["wm"].shape
        )
        if seed == 3711:
            methods.update(predict(train, test))
        d = pd.DataFrame(
            {k: v.ravel() for k, v in {**z, **methods}.items() if v.ndim == 3}
        )
        d["terrain"] = d.index // 384
        d["start"] = d.index // 6 % 64
        d["action"] = d.index % 6
        raw.append(d.assign(seed=seed))
        for name, v in methods.items():
            for label in ("physical", "duration", "held2", "event", "both3", "reach4"):
                effects.append(
                    {
                        "seed": seed,
                        "score": name,
                        "label": label,
                        **direction(
                            v, z[label], 0.039999 if label == "duration" else 0
                        ),
                    }
                )
            for i in range(2):
                for label in ("event", "both3", "reach4"):
                    choices.append(
                        {
                            "seed": seed,
                            "score": name,
                            "label": label,
                            "terrain": i,
                            **compare(v[i], z[label][i]),
                        }
                    )
    pd.DataFrame(flips).to_csv(out / "reversals.csv", index=False)
    pd.concat(raw).to_csv(out / "branches.csv", index=False)
    a = pd.DataFrame(effects)
    a.to_csv(out / "effects.csv", index=False)
    b = pd.DataFrame(choices)
    b.to_csv(out / "choices.csv", index=False)
    print(
        a.query("seed==3711")
        .pivot(index="score", columns="label", values="accuracy")
        .round(3)
    )
    print(
        b.query("seed==3711 and label=='reach4'").pivot(
            index="score", columns="terrain", values="chosen"
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.src, args.out)
