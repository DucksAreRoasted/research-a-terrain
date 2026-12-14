"""P35. Vary the scoring horizon on identical physical suffixes, with leakage checks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_stone_rank_report import concordance


def scores(z, h):
    live = z["valid"]
    length = live.sum(0)
    if (
        h <= 0
        or not length.min()
        or len(live) < h
        and live[-1].any()
        and not ((z["failed"][-1] | z["passed"][-1]) | ~live[-1]).all()
    ):
        raise ValueError("Incomplete window")
    n = len(length) // 6
    stop = np.minimum(h, length)
    r = np.where(live[:h], z["reward"][:h], 0.0)
    disc = 0.99 ** np.arange(len(r))[:, None]
    total = (disc * r).cumsum(0)
    common = np.where(z["order"] < 5, stop, h).reshape(6, n).min(0)
    shared = np.tile(common, 6)
    held = z["steady"][:, :, :3]
    return {
        "reward": total[-1],
        "equal": total[shared - 1, np.arange(len(length))],
        "undiscounted": r.sum(0, dtype=float),
        "survival": stop,
        "loaded": (z["loaded"][:h] * live[:h]).sum(0),
        "support": ((held >= 0) & (held + 20 <= 10 * h)).sum((1, 2)),
        "distance": z["x"][stop - 1, np.arange(len(length))],
    }


def menu(z):
    n = len(z["order"]) // 6
    idx = np.argsort(np.arange(6 * n) % n * 6 + z["order"]).reshape(n, 6)
    np.testing.assert_array_equal(z["order"][idx], np.tile(np.arange(6), (n, 1)))
    np.testing.assert_array_equal(idx % n, np.tile(np.arange(n)[:, None], (1, 6)))
    return idx


def compare(x, y):
    if x.shape != y.shape or x.shape[1] != 6:
        raise ValueError("Expected five choices and repeat")
    a = x[:, :5].astype(float)
    b = y[:, :5].astype(float)
    i = np.arange(len(a))
    best = a == a.max(1, keepdims=True)
    winner = a.argmax(1)
    value = b[i, winner]
    states, pairs, acc = concordance(a, b)
    return {
        "n": len(i),
        "chosen": value.sum(),
        "base": b[:, 0].sum(),
        "repeat": y[:, 5].sum(),
        "attainable": b.max(1).sum(),
        "changed": (winner > 0).sum(),
        "won": (value > b[:, 0]).sum(),
        "lost": (value < b[:, 0]).sum(),
        "ties": (best.sum(1) > 1).sum(),
        "tie_average": ((b * best).sum(1) / best.sum(1)).sum(),
        "informative": states,
        "pairs": pairs,
        "accuracy": acc,
    }


def survivors(x, y, alive):
    """Within-start accuracy only where both actions survive the cutoff."""
    i, j = np.triu_indices(5, 1)
    ok = alive[:, i] & alive[:, j] & (y[:, i] != y[:, j])
    sign = np.sign(x[:, i].astype(float) - x[:, j]) * np.sign(
        y[:, i].astype(float) - y[:, j]
    )
    pairs = ok.sum(1)
    keep = pairs > 0
    hits = ((sign + 1) * 0.5 * ok).sum(1)
    return {
        "live_states": int(keep.sum()),
        "live_pairs": int(ok.sum()),
        "live_accuracy": (hits[keep] / pairs[keep]).mean() if keep.any() else np.nan,
    }


def evaluate(path, tick):
    with np.load(path) as f:
        z = dict(f)
    idx = menu(z)
    live = z["valid"]
    assert live.shape == z["reward"].shape and np.isfinite(z["reward"]).all()
    lengths = live.sum(0)
    np.testing.assert_array_equal(live, np.arange(len(live))[:, None] < lengths)
    assert (
        (z["failed"] | z["passed"])[lengths - 1, np.arange(len(lengths))]
        | (lengths + tick == 1050)
    ).all()
    assert not (z["reward"][~live] != 0).any()
    assert np.array_equal(z["state"], np.tile(z["state"][: len(idx)], (6, 1)))
    reach = z["reach"]
    t4 = np.where(reach[:, :, 3] >= 0, reach[:, :, 3], np.inf).min(1)[idx]
    result = []
    decisions = []
    outcomes = {
        "reach4": np.isfinite(t4),
        "both3": (z["steady"][:, :, 2] >= 0).all(1)[idx],
        "reach5": (reach[:, :, 4] >= 0).any(1)[idx],
        "pass": z["passed"][lengths - 1, np.arange(len(lengths))][idx],
    }
    for h in sorted({32, 64, 96, 128, 160, 192, 224, 256, 360 - tick}):
        # Mark onset of a qualifying contact even when confirmation comes later.
        early = (t4[:, :5] < 10 * h).any(1)
        for key, x in scores(z, h).items():
            a = x[idx]
            info = {"seed": int(z["seed"]), "fork": tick, "h": h, "score": key}
            for label, y in outcomes.items():
                result.append(
                    {
                        **info,
                        "label": label,
                        "overlap4": int(early.sum()),
                        **compare(a, y),
                        **survivors(a, y, lengths[idx] > h),
                    }
                )
            chosen = a[:, :5].argmax(1)
            for i, k in enumerate(chosen):
                decisions.append(
                    {
                        **info,
                        "start": i,
                        "action": k,
                        "overlap4": early[i],
                        "arrival": outcomes["reach4"][i, k],
                        "normal": outcomes["reach4"][i, 0],
                    }
                )
    return pd.DataFrame(result), pd.DataFrame(decisions)


def run(src, out):
    results = [
        evaluate(src / str(seed) / f"fork{t}.npz", t)
        for seed in (3411, 3511)
        for t in (200, 265)
    ]
    table = pd.concat([a for a, _ in results], ignore_index=True)
    choices = pd.concat([b for _, b in results], ignore_index=True)
    out.mkdir(exist_ok=True, parents=True)
    table.to_csv(out / "summary.csv", index=False)
    choices.to_csv(
        out / "choices.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(
        table.query("label=='reach4' and (score=='reward' or h+fork==360)")
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.src, args.out)
