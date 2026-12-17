"""Pairwise recovery value. Features come exclusively from imagined trajectories."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from m714_report import feasible, transfers

ROOT = Path("results/btp/m716")
DEV = (7131, 7132, 7133, 7151, 7152, 7153, 7161, 7162, 7163)
MODES = ("single", "ensemble", "joint")


def descriptors(z):
    """Axes are time, particles, roots, policy, candidates, state channels."""
    valid = np.cumsum(z[..., 9], axis=0) == 0
    # Freeze at first predicted termination instead of using the subsequent motion.
    index = np.minimum(
        np.arange(len(z)).reshape((-1,) + (1,) * (valid.ndim - 1)), valid.sum(0)[None]
    )
    v = np.take_along_axis(z, index[..., None], axis=0)
    p = v[..., 0]
    velocity = v[..., 3:6]
    force = v[..., 7:9].clip(0, 1600)
    diff = force[..., 0] - force[..., 1]
    a = [feasible(z), valid.mean(0), v[..., 10].max(0), transfers(force[8:]).clip(0, 6)]
    for lo, hi in [(8, 16), (16, 32), (32, 60), (60, 100)]:
        t = slice(lo, hi)
        f = force[t]
        speed = velocity[t]
        change = np.diff(diff[t], axis=0)
        a.extend(
            [
                valid[hi - 1],
                v[t, ..., 10].mean(0),
                p[hi - 1] - p[lo - 1],
                speed[..., 0].min(0),
                abs(speed[..., 1]).max(0),
                abs(speed[..., 2]).max(0),
                v[t, ..., 6].min(0),
                v[t, ..., 6].mean(0),
                (f.sum(-1) < 50).mean(0),
                f.max((0, -1)),
                abs(diff[t]).mean(0),
                abs(change).max(0),
                abs(diff[t].mean(0)),
                transfers(f),
            ]
        )
        if z.shape[-1] == 23:
            relative = v[t, ..., 11:17] - v[t, ..., 17:23]
            a.extend(
                [
                    np.linalg.norm(relative, axis=-1).max(0),
                    np.linalg.norm(np.diff(relative, axis=0), axis=-1).mean(0),
                ]
            )
    return np.stack(a, -1).astype(np.float64)


def features(wm, particles):
    # No simulator state, experiment ID, trigger time or intervention ID.
    a = descriptors(wm[:, None])[0]
    b = descriptors(particles)
    c = np.concatenate([b.mean(0), b.std(0)], -1)
    return {"single": a, "ensemble": c, "joint": np.concatenate([a, c], -1)}


def dataset(folder, seed):
    a = np.load(folder / f"traces_{seed}.npy", mmap_mode="r")
    b = np.load(folder / f"particles_{seed}.npy", mmap_mode="r")
    t = perf_counter()
    x = features(a[:, 1, :, :, :9], b.swapaxes(0, 1)[:, :, :, :, :9])
    elapsed = perf_counter() - t
    y = feasible(a[:, 0, :, :, :9]).astype(float)
    return x, y, elapsed


def center(v):
    return v - v.mean(1, keepdims=True)


def fit(x, y, reg):
    """Equivalent to fitting all ordered action differences with equal root weights."""
    u = center(x).reshape(-1, x.shape[-1])
    b = center(y).flatten()
    scale = np.maximum(1e-8, np.sqrt((u * u).mean(0)))
    u = u / scale
    return (
        np.linalg.solve(u.T @ u / len(b) + reg * np.eye(u.shape[1]), u.T @ b / len(b))
        / scale
    )


def auc(score, y):
    positive = y[:, :, None] > y[:, None, :]
    rank = (score[:, :, None] > score[:, None, :]) + 0.5 * (
        score[:, :, None] == score[:, None, :]
    )
    count = positive.sum((1, 2))
    return np.where(count, (positive * rank).sum((1, 2)) / np.maximum(1, count), np.nan)


def train():
    data = [dataset(ROOT.parent / ("m714" if i < 7150 else "m715"), i) for i in DEV]
    ids = np.concatenate(
        [np.full(len(y) * 2, i) for (_, y, _), i in zip(data, DEV, strict=True)]
    )
    y = np.concatenate([y.reshape(-1, 9) for _, y, _ in data])
    print("roots", len(y) // 2, "features s", sum(t for _, _, t in data))
    out = []
    for mode in MODES:
        x = np.concatenate([v[mode].reshape(len(y) * 2, 9, -1) for v, y, _ in data])
        for reg in (0.1, 1.0, 10.0):
            cv = np.zeros_like(y)
            times = []
            for seed in DEV:
                use = ids != seed
                t = perf_counter()
                w = fit(x[use], y[use], reg)
                times.append(perf_counter() - t)
                cv[~use] = x[~use] @ w
            q = y[np.arange(len(y)), cv.argmax(1)]
            out.append(
                [
                    mode,
                    reg,
                    np.nanmean(auc(cv, y)),
                    q.sum(),
                    q[1::2].sum(),
                    np.median(times) * 1000,
                ]
            )
    table = pd.DataFrame(
        out, columns=["mode", "reg", "auc", "passed", "m711", "fit_ms"]
    )
    print(table)
    ROOT.mkdir(exist_ok=True)
    table.to_csv(ROOT / "cv.csv", index=False)
    row = table.sort_values(["auc", "passed"], ascending=False).iloc[0]
    x = np.concatenate([v[row["mode"]].reshape(len(y) * 2, 9, -1) for v, y, _ in data])
    w = fit(x, y, row.reg)
    np.savez(ROOT / "rank.npz", weights=w, mode=row["mode"], reg=row.reg, train=DEV)
    print(
        "locked", row["mode"], row.reg, "mean no-op,random", y[:, 0].sum(), y.sum() / 9
    )


if __name__ == "__main__":
    train()
