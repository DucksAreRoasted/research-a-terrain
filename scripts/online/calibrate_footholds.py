"""Calibrate a frozen FPM offline on next-footfall labels from training terrain."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research_a.online.footholds import FootholdPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(310)
    model = FootholdPredictor()
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    with np.load(args.training_data) as data:
        if str(data["split"]) != "train":
            parser.error("Calibration requires trajectories from training terrain")
        x, y, mask = (torch.from_numpy(data[key]) for key in ("x", "y", "valid"))
    indices = mask.any(1).nonzero().flatten()
    if len(indices) == 0:
        parser.error("No valid future touchdowns in the calibration trajectories")
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    for _ in range(25):
        for ids in indices[torch.randperm(len(indices))].split(256):
            error = F.huber_loss(
                model(x[ids]), y[ids], delta=0.01, reduction="none"
            ).mean(-1)
            optimizer.zero_grad(set_to_none=True)
            ((error * mask[ids]).sum() / mask[ids].sum()).backward()
            optimizer.step()
    torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    main()
