"""P34. Same-start concordance, realized selections and attainable support."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns

LABELS = ["local", "both2", "support3", "both3", "reach4", "passed"]


def projected(z, row):
    xy = (z["wm_feet"] - z["origin"][None, :, None, :])[..., :2]
    tops = z["top"][
        np.arange(xy.shape[1]) % len(z["top"]), 15 * row : 15 * (row + 1), :, :2
    ]
    lo, hi = tops.min(-2), tops.max(-2)
    pts = xy[..., None, :]
    margin = (
        np.minimum(pts - lo[None, :, None], hi[None, :, None] - pts).min(-1).max(-1)
    )
    alive = ~np.logical_or.accumulate(z["wm_failed"], axis=0)
    score = (
        alive[..., None]
        * z["wm_contact"]
        / (1 + np.exp(np.clip(-margin / 0.02, -60, 60)))
    )
    return np.minimum(score[1:], score[:-1]).max((0, 2))


def read(src, tick):
    with np.load(src / f"fork{tick}.npz") as f:
        z = dict(f)
    order = z["order"]
    n = len(order) // 6
    row = {200: 0, 265: 1}[tick]
    length = z["valid"].sum(0)
    ix = np.arange(len(order))
    end = length - 1
    assert (z["passed"][end, ix] | z["failed"][end, ix] | (length + tick == 1050)).all()
    assert np.array_equal(z["valid"], np.arange(len(z["valid"]))[:, None] < length)
    assert np.array_equal(z["state"], np.tile(z["state"][:n], (6, 1)))
    t = z["steady"] >= 0
    d = pd.DataFrame(
        {
            "fork": tick,
            "seed": int(z["seed"]),
            "start": ix % n,
            "tile": ix % len(z["top"]),
            "action": order,
            "wm": returns(z["wm_reward"], z["wm_failed"]),
            "physical": returns(z["reward"][:32], z["failed"][:32]),
            "projection": projected(z, row),
            "local": (z["short"][:, :, row] >= 0).any(1),
            "both2": t[:, :, 1].all(1),
            "support3": t[:, :, 2].any(1),
            "both3": t[:, :, 2].all(1),
            "reach4": (z["reach"][:, :, 3] >= 0).any(1),
            "passed": z["passed"][end, ix],
            "steps": tick + length,
        }
    )
    return d.sort_values(["start", "action"])


def concordance(x, y):
    if (
        x.shape != y.shape
        or x.ndim != 2
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid score or outcome")
    i, j = np.triu_indices(x.shape[1], 1)
    delta = np.sign(x[:, i] - x[:, j]) * np.sign(y[:, i] - y[:, j])
    valid = y[:, i] != y[:, j]
    count = valid.sum(1)
    hits = ((delta + 1) * 0.5 * valid).sum(1)
    ok = count > 0
    return (
        int(ok.sum()),
        int(count.sum()),
        (hits[ok] / count[ok]).mean() if ok.any() else np.nan,
    )


def analyze(d):
    mat = {}
    for k in ["wm", "projection", "physical", *LABELS]:
        p = d.pivot(index=["fork", "seed", "start"], columns="action", values=k)
        if list(p.columns) != list(range(6)) or p.isna().any().any():
            raise ValueError("Incomplete menu")
        mat[k] = p.to_numpy(dtype=float)
    np.testing.assert_allclose(mat["wm"][:, 0], mat["wm"][:, 5], rtol=0, atol=2e-5)
    records = []
    i = np.arange(len(p))
    for score in ("wm", "projection", "physical"):
        x = mat[score][:, :5]
        winner = x.argmax(1)
        for label in ["physical", *LABELS]:
            y = mat[label][:, :5]
            states, pairs, acc = concordance(x, y)
            chosen = y[i, winner]
            records.append(
                {
                    "score": score,
                    "label": label,
                    "n": len(i),
                    "informative": states,
                    "pairs": pairs,
                    "accuracy": acc,
                    "changes": (winner != 0).sum(),
                    "selected": chosen.sum(),
                    "baseline": y[:, 0].sum(),
                    "repeat": mat[label][:, 5].sum(),
                    "uniform": y.mean(1).sum(),
                    "oracle": y.max(1).sum(),
                    "win": (chosen > y[:, 0]).sum(),
                    "loss": (chosen < y[:, 0]).sum(),
                }
            )
    return pd.DataFrame(records)


def report(d, out):
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "branches.csv", index=False)
    table = pd.concat([analyze(g).assign(fork=tick) for tick, g in d.groupby("fork")])
    table.to_csv(out / "summary.csv", index=False)
    print(
        table.query(
            "score=='wm' or (score!='wm' and label in ['both2','both3','reach4','local'])"
        )
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(pd.concat([read(args.src, tick) for tick in [200, 265]]), args.out)
