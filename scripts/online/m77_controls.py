"""Control for solver variability, action magnitude and trial identity."""

import gc
import json

import numpy as np
import pandas as pd
import torch
from m75_fork import experiment
from m77_direction import OUT, ROOT


def main():
    cases = json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"]
    v = np.loadtxt(OUT.parent / "m75/timing/velocities.csv", delimiter=",")[16:]
    runs = sorted(ROOT.glob("*.paired.csv"))
    assert len(runs) == 5
    for path in runs:
        key = path.name.split(".")[0]
        case = next(c for c in cases if c["case"] == key)
        d = np.load(ROOT / f"{key}.npy")
        rng = np.random.default_rng(7700 + case["index"])
        random = rng.normal(size=d.shape)
        random /= np.linalg.norm(random, axis=1, keepdims=True)
        live = np.linalg.norm(d, axis=1) > 0
        random[~live] = 0
        swapped = d.copy()
        swapped[live] = np.roll(d[live], 1, axis=0)
        frames = []
        for label, pulse in [
            ("repeat", np.zeros_like(d)),
            ("swap", swapped),
            ("random", random),
        ]:
            gc.collect()
            torch.cuda.empty_cache()
            frame = experiment(
                case, v, offset=0, prefix=(0.08 * pulse).astype("float32")
            )
            frame["trial"] += 16
            frame["group"] = label
            frame["cosine"] = (d * pulse).sum(1)[frame.trial - 16]
            frames.append(frame)
            print(
                key,
                label,
                frame.query("0<probe<9").safe.sum(),
                frame.cosine.mean(),
                flush=True,
            )
        pd.concat(frames, ignore_index=True).to_csv(
            ROOT / f"{key}.checks.csv", index=False
        )


if __name__ == "__main__":
    main()
