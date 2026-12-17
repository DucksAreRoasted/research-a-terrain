"""Evaluate feasibility of the sampled continuation set, not all possible actions."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/btp/m714")
SEEDS = (7131, 7132, 7133)


def read(folder=ROOT):
    d = pd.concat(
        [pd.read_csv(ROOT / f"roots_{i}.csv") for i in SEEDS], ignore_index=True
    )
    x = np.concatenate([np.load(folder / f"traces_{i}.npy") for i in SEEDS], axis=2)
    return d, x


def transfers(load):
    active = (load > 100) & ((load - load[..., ::-1]) > 64)
    stable = active[2:] & active[1:-1] & active[:-2]
    last = np.zeros_like(stable[0, ..., 0], dtype=int)
    count = np.zeros_like(last)
    for a in stable:
        side = a[..., 0].astype(int) - a[..., 1]
        count += last * side < 0
        last = np.where(side, side, last)
    return count


def feasible(x):
    survives = ~x[..., 9].astype(bool).any(0)
    walk = x[-1, ..., 0] - x[7, ..., 0]
    swaps = transfers(x[8:, ..., 7:9])
    return survives & (walk >= 0.20) & (swaps >= 3)


def delta(y):
    return y[:, 1, 1:9].mean(-1) - y[:, 0, 1:9].mean(-1)


def summarize(d, x):
    ok = feasible(x)
    for k, name in enumerate(["mj", "wm", "forced", "one"]):
        d[name] = delta(ok[k])
        d[name + "_x"] = delta(x[-1, k, ..., 0] - x[7, k, ..., 0])
        d[name + "_safe"] = delta(x[:, k, ..., 9].max(0) == 0)
        d[name + "_risk"] = delta(-x[:, k, ..., 10].max(0))
        d[name + "_rate"] = ok[k, ..., 1:9].mean((1, 2))
    return d


if __name__ == "__main__":
    d, x = read()
    d = summarize(d, x)
    if (ROOT / "first").exists():
        d["repeat"] = delta(feasible(read(ROOT / "first")[1])[0])
    d.to_csv(ROOT / "decision.csv", index=False)
    print(d.groupby("kind")[["mj_rate", "wm_rate", "forced_rate", "one_rate"]].mean())
    f = d[d.kind != "stairs"]
    print("physics options delta", f.mj.value_counts().sort_index())
    for key in ["wm", "forced", "one", "wm_risk", "forced_risk", "repeat"]:
        if key not in d:
            continue
        print(
            key,
            [
                (
                    int((g.mj * g[key] > 0).sum()),
                    int((g.mj * g[key] < 0).sum()),
                    int((g[key] == 0).sum()),
                )
                for _, g in f[f.mj != 0].groupby("window")
            ],
        )
    print(
        d[d.kind == "stairs"][["seed", "window", "mj_x", "wm_x", "forced_x"]].round(3)
    )
    for k in [1, 4, 8, 16, 25, 50, 75, 100]:
        alive = x[:k, 0, ..., 9].max(0) == 0
        y = x[k - 1]
        print(
            k,
            "pos mm / support mismatch / joint speed diff",
            [
                (
                    round(
                        1000
                        * np.median(np.linalg.norm((v - y[0])[alive, :3], axis=-1)),
                        1,
                    ),
                    round(
                        np.mean(v[alive, 7:9].argmax(1) != y[0][alive, 7:9].argmax(1)),
                        3,
                    ),
                    round(np.mean(abs((v - y[0])[alive, 11:])), 3),
                )
                for v in y[1:]
            ],
        )
