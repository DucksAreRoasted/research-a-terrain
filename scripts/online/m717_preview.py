"""Offline simulator prefix followed by autonomous learned dynamics."""

import gc

import torch
from m714_fork import run
from m716_data import EARLY, HARD, ROOT


def collect(seeds, levels, folder=ROOT, preview=35):
    for i, d in zip(seeds, levels, strict=True):
        if not (folder / f"preview{preview}_{i}.npy").exists():
            gc.collect()
            torch.cuda.empty_cache()
            run(("unseen", d, i), directory=folder, preview=preview)


if __name__ == "__main__":
    collect(HARD, (0.96, 0.98, 0.99, 0.97))
    collect(EARLY, (0.93, 0.96, 0.99))
