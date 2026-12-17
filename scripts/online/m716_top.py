"""Secondary model chosen by dev top-1 recovery, with a separate ranking model."""

import numpy as np
import pandas as pd
from m716_rank import DEV, ROOT, dataset, fit


def train():
    row = (
        pd.read_csv(ROOT / "cv.csv")
        .sort_values(["m711", "auc"], ascending=False)
        .iloc[0]
    )
    mode = row["mode"]
    data = [dataset(ROOT.parent / ("m714" if i < 7150 else "m715"), i) for i in DEV]
    x = np.concatenate([v[mode].reshape(len(y) * 2, 9, -1) for v, y, _ in data])
    y = np.concatenate([y.reshape(-1, 9) for _, y, _ in data])
    np.savez(
        ROOT / "top.npz", weights=fit(x, y, row.reg), mode=mode, reg=row.reg, train=DEV
    )


if __name__ == "__main__":
    train()
