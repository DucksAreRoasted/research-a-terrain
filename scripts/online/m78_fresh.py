"""No early change reference and paired results for the new root velocities."""

import gc
import json

import numpy as np
import pandas as pd
import torch
from m78_regression import OUT, ROOT, experiment


def main():
    folder = ROOT / "fresh"
    v = np.loadtxt(folder / "velocity.csv", delimiter=",")
    assert len(v) == 16
    cases = json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"]
    runs = sorted(folder.glob("*.physical.csv"))
    assert len(runs) == 5
    frames = []
    for path in runs:
        key = path.name.split(".")[0]
        c = next(item for item in cases if item["case"] == key)
        zero = folder / f"{key}.zero.csv"
        if not zero.exists():
            gc.collect()
            torch.cuda.empty_cache()
            z = experiment(c, v, offset=0, prefix=np.zeros((16, 29), dtype=np.float32))
            z["trial"] += 16
            z["mode"] = "zero"
            z["radius"] = 0
            z.to_csv(zero, index=False)
        frames.extend([pd.read_csv(zero), pd.read_csv(path)])
    x = pd.concat(frames, ignore_index=True).query("0<probe<9")
    assert len(x) == 6400
    b = x.pivot_table(
        index=["case", "trial"],
        columns=["mode", "radius"],
        values="safe",
        aggfunc="sum",
    )
    assert b.shape == (80, 5) and not b.isna().any().any()
    b.to_csv(folder / "comparison.csv")
    print(b.groupby("case").sum().to_string())
    print(b.sum(), (b > 0).sum())
    for gap in (
        b["anchor"][0.08] - b["original"][0.08],
        b["anchor"][0.08] - b["anchor"][-0.08],
        b["original"][0.08] - b["original"][-0.08],
        b["anchor"][0.08] - b["zero"][0],
    ):
        print("win loss tie", (gap > 0).sum(), (gap < 0).sum(), (gap == 0).sum())


if __name__ == "__main__":
    main()
