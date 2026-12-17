"""Time the optional contact observer on identical recorded control inputs."""

import json
import time

import numpy as np
import torch
import warp as wp
from m71_data import OUT, ContactLabels, setup, unpack


@torch.no_grad()
def benchmark():
    _, _, e, g, _s = setup(17000, "train")
    with np.load(OUT / "train_17000.npz") as z:
        raw = torch.as_tensor(z["raw"][125:225], device=e.device)
        targets = torch.as_tensor(z["target"][125:225], device=e.device)
    labels = ContactLabels(e)
    actions = (targets - e.joints.default) / 0.25
    stats = {False: [], True: []}
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    for enabled in [False, True, True, False] * 3:
        e.contact_observer = labels if enabled else None
        e.steps.fill_(125)
        warm.zero_()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for x, u in zip(raw, actions, strict=True):
            e.qpos.copy_(x[:, :36])
            e.qvel.copy_(x[:, 36:])
            if enabled:
                labels.begin(g, unpack(x))
            e.step(u)
            if enabled:
                labels.integrated()
        torch.cuda.synchronize()
        stats[enabled].append(1000 * (time.perf_counter() - t0) / len(raw))
    ms = {str(k): float(np.median(v[1:])) for k, v in stats.items()}
    print(ms)
    (OUT / "sampling_speed.json").write_text(
        json.dumps({"ms": ms, "trials": stats}, indent=2)
    )


if __name__ == "__main__":
    benchmark()
