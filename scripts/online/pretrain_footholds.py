"""Bootstrap the causal FPM from complete real trajectories, splitting by terrain."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research_a.models.rollout import unpack
from research_a.online.footholds import FootholdPredictor, foothold_input
from research_a.replay.fpm import labels


def dataset(root, split, device):
    chunks = []
    for episode in sorted((root / split / "episodes").glob("*.npz")):
        raw = root / split / "logs" / f"g1_walk_0deg_{episode.stem}.npz"
        with np.load(episode) as e, np.load(raw) as log:
            targets = labels(
                log["foot_load"],
                log["truth_pose"],
                log["foot_center_world"],
                terminated=str(e["0_status"]) == "terminated",
            )
            y, valid = targets["xy"], targets["valid"]
            state = torch.tensor(e["0_state"][: len(y)], dtype=torch.float32)
            cmd = torch.tensor(e["0_command"], dtype=state.dtype).expand(len(y), 3)
            chunks.append(
                (
                    foothold_input(unpack(state), cmd),
                    torch.FloatTensor(y),
                    torch.from_numpy(valid),
                )
            )
    return [torch.cat(column).to(device) for column in zip(*chunks, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(109)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, mask = dataset(args.root, "train", device)
    vx, vy, vm = dataset(args.root, "validation", device)
    model = FootholdPredictor().to(device)
    model.mean.copy_(x[mask.any(1)].mean(0))
    model.scale.copy_(x[mask.any(1)].std(0).clamp_min(0.1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train = mask.any(1).nonzero().flatten()
    for _ in range(50):
        for ids in train[torch.randperm(len(train), device=device)].split(512):
            err = F.huber_loss(
                model(x[ids]), y[ids], reduction="none", delta=0.01
            ).mean(-1)
            loss = (err * mask[ids]).sum() / mask[ids].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        pred = model(vx)
        fixed = vx.new_tensor([[0, 0.11], [0, -0.11]])
        report = dict(
            train_feet=int(mask.sum()),
            validation_feet=int(vm.sum()),
            fpm_mm=float((pred - vy).norm(dim=-1)[vm].mean() * 1000),
            fixed_mm=float((fixed - vy).norm(dim=-1)[vm].mean() * 1000),
        )
    torch.save(model.cpu().state_dict(), args.output / "fpm.pt")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
