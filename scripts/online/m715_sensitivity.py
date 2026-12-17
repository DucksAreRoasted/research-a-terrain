"""Test how the assessment changes with the number of required weight transfers."""

import numpy as np
import pandas as pd
from m714_report import transfers
from m715_choose import HARD, HELD, OUT, ROOT, SEEDS


def audit():
    rows = []
    for folder, seeds in [(ROOT, SEEDS), (OUT, HELD), (OUT, HARD)]:
        for i in seeds:
            x = np.load(folder / f"traces_{i}.npy")[:, :2, ..., 1:9, :11]
            p = np.load(folder / f"particles_{i}.npy").swapaxes(0, 1)[..., 1:9, :]
            a = np.concatenate([x, p], axis=1)
            count = transfers(a[8:, ..., 7:9])
            alive = a[..., 9].max(0) == 0
            progress = a[-1, ..., 0] - a[7, ..., 0]
            for k in [2, 3, 4]:
                for distance in [0.1, 0.2, 0.3]:
                    ok = alive & (count >= k) & (progress >= distance)
                    y, w = ok[:2].astype(float)
                    boot = ok[2:].mean(0)
                    rows.append(
                        [
                            seeds[0],
                            i,
                            len(y),
                            k,
                            distance,
                            ((w - y) ** 2).mean(),
                            ((boot - y) ** 2).mean(),
                        ]
                    )
    df = pd.DataFrame(
        rows, columns=["group", "seed", "n", "transfers", "distance", "wm", "boot"]
    )
    df.to_csv(OUT / "sensitivity.csv", index=False)
    grouped = df.groupby(["group", "transfers", "distance"])
    avg = grouped[["wm", "boot"]].mean()
    print((avg.wm > avg.boot).groupby(level=0).sum())
    print(avg.xs(0.2, level="distance"))


if __name__ == "__main__":
    audit()
