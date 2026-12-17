"""Nominal physical trajectories for offline policy sensitivity estimation."""

import gc

import numpy as np
import torch
from m79_record import ROOT as PREV
from m79_record import cases, run

ROOT = PREV.parent / "m710"


def velocities(split):
    seed = {"check": 71009, "confirm": 71010}[split]
    return np.random.default_rng(seed).uniform(-0.03, 0.03, (16, 2))


if __name__ == "__main__":
    for split in ["check", "confirm"]:
        directory = ROOT / split
        directory.mkdir(parents=True, exist_ok=True)
        for c in cases():
            gc.collect()
            torch.cuda.empty_cache()
            run(c, 0, velocity=velocities(split), directory=directory)
