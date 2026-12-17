"""Export teacher choices from independent 45+55 previews; no evaluation labels."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from m714_report import feasible
from m717_eval import ROOT, choose

ACTIONS = (
    "nominal",
    "pitch+",
    "pitch-",
    "roll+",
    "roll-",
    "flex+",
    "flex-",
    "ankle+",
    "ankle-",
)


def select(preview):
    """Select once at the root, before the 8 scheduled M7.11 control ticks."""
    if (
        preview.ndim != 4
        or preview.shape[0] != 100
        or preview.shape[2] != 9
        or preview.shape[3] < 11
        or not np.isfinite(preview).all()
    ):
        raise ValueError("Expected finite 100 x roots x 9 x channels predictions")
    values, _ = choose(preview)
    idx = values.argmax(1)
    safe = feasible(preview)
    return pd.DataFrame(
        {
            "action": np.array(ACTIONS)[idx],
            "index": idx,
            "predicted_ok": safe[np.arange(len(idx)), idx],
            "predicted_count": safe.sum(1),
            "predicted_gain": values.max(1) - values[:, 0],
        }
    )


def export(folder: Path, seeds):
    rows = []
    times = []
    for seed in seeds:
        x = np.load(folder / f"preview45_{seed}.npy")[:, :, 1, :9]
        roots = pd.read_csv(folder / f"{seed}.csv")[["lane", "start", "kind"]]
        t = perf_counter()
        d = select(x)
        times.append(perf_counter() - t)
        assert len(d) == len(roots)
        rows.append(pd.concat([roots, d], axis=1).assign(seed=seed))
    print("median CPU selection ms/batch", 1000 * np.median(times))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    data = export(
        ROOT,
        [
            *range(7171, 7175),
            *range(7181, 7184),
            *range(7191, 7195),
            *range(7201, 7205),
        ],
    )
    data.to_csv(ROOT / "teacher_choices.csv", index=False)
