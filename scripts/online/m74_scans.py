"""Replay archived physical poses through the original causal depth pipeline."""

from pathlib import Path

import numpy as np
import torch
from m71_data import OUT, setup

from research_a.models.rollout import unpack
from research_a.online.policy import frame

ROOT = Path("results/btp/m74")


@torch.no_grad()
def reconstruct(step, actor, e, sensor, data):
    with np.load(OUT / f"train_{step}.npz") as z:
        cmd = torch.as_tensor(z["cmd"], device="cuda")
    scans = []
    for tick, raw in enumerate(data["state"]):
        scans.append(
            sensor.observe(
                raw,
                e.steps.new_full(e.steps.shape, tick),
                e.episode,
                tick,
                command=cmd[tick],
            ).clone()
        )
    scans = torch.stack(scans)
    t, j = data["active"].nonzero().T
    errors = []
    for a, b in zip(t.split(1024), j.split(1024), strict=True):
        h = frame(unpack(data["state"][a, b]), e.joints.default, data["previous"][a, b])
        action = actor.transform(
            actor.mean(h[:, None], None, cmd[a, b], scans[a, b])
        ).clamp(-10, 10)
        errors.append((e.joints.targets(action) - data["target"][a, b]).abs().amax(-1))
    err = torch.cat(errors)
    print(
        "reconstruction",
        step,
        scans.shape,
        err.mean().item(),
        err.max().item(),
        flush=True,
    )
    assert err.max() < 1e-3
    return cmd, scans


if __name__ == "__main__":
    from m71_train import dataset

    def save(step):
        _, actor, e, _, sensor = setup(step, "train")
        obs = reconstruct(step, actor, e, sensor, dataset(step, "train"))
        torch.save(tuple(x.cpu() for x in obs), ROOT / f"obs_{step}.pt")

    ROOT.mkdir(parents=True, exist_ok=True)
    for step in (16000, 13000, 17000):
        save(step)
