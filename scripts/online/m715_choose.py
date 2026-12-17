"""Choose a single recovery action at the root. Exact ties prefer no intervention."""

import numpy as np
import pandas as pd
from m715_report import HELD, OUT, ROOT, SEEDS, feasible

HARD = (7161, 7162, 7163)


def choose(folder, seeds):
    parts = []
    for i in seeds:
        d = pd.read_csv(folder / f"roots_{i}.csv")
        x = np.load(folder / f"traces_{i}.npy")
        p = np.load(folder / f"particles_{i}.npy").swapaxes(0, 1)
        y, w = feasible(x)[:2, :, 1, :9]
        a = feasible(p).mean(0)[:, 1, :9]
        d["base"] = y[:, 0].astype(int)
        d["best"] = y.any(1).astype(int)
        d["uniform"] = y.mean(1)
        for label, score in [("wm", w), ("boot", a)]:
            wins = y[:, :, None] & ~y[:, None, :]
            rank = (score[:, :, None] > score[:, None, :]) + 0.5 * (
                score[:, :, None] == score[:, None, :]
            )
            count = wins.sum((1, 2))
            d[label + "_auc"] = np.where(
                count > 0, (rank * wins).sum((1, 2)) / np.maximum(1, count), np.nan
            )
            pick = score.argmax(1)
            d[label + "_pick"] = pick
            d[label] = y[np.arange(len(y)), pick].astype(int)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    print(d.groupby("seed")[["base", "wm", "boot", "uniform", "best"]].sum())
    print(
        "switches",
        d.boot_pick.ne(0).sum(),
        "improved",
        (d.boot > d.base).sum(),
        "worse",
        (d.boot < d.base).sum(),
    )
    print(d.groupby("kind")[["base", "wm", "boot", "best"]].sum())
    print(d[["wm_auc", "boot_auc"]].agg(["count", "mean"]))
    return d


if __name__ == "__main__":
    for folder, seeds, name in [
        (ROOT, SEEDS, "cases"),
        (OUT, HELD, "early"),
        (OUT, HARD, "hard"),
    ]:
        choose(folder, seeds).to_csv(folder / f"{name}_actions.csv", index=False)
