"""Separate tile seeds for model selection and final evaluation."""

from m71_data import OUT as PRIOR
from m71_data import STEPS, collect

OUT = PRIOR.parent / "m7_1b"
SPLITS = {"dev": ("train", [3, 7, 11], 713), "holdout": ("test", [5, 12, 18], 714)}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for key, (split, rows, seed) in SPLITS.items():
        for step in STEPS:
            path = OUT / f"{key}_{step}.npz"
            if not path.exists():
                collect(step, split, rows=rows, seed=seed, output=path)
