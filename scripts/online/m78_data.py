"""Matched four-tick action pulses with identical pre-contact solver state."""

import gc

import numpy as np
import torch
import warp as wp
from m71_data import OUT as SOURCE
from m71_data import STEPS, ContactLabels, setup, unpack

from research_a.robots.g1 import CONTROL_DT

ROOT = SOURCE.parent / "m78"
N = 96
H = 4


def indices(z, n, rng):
    load = z["load"]
    strike = np.zeros_like(load, dtype=bool)
    strike[2:] = (load[2:] > 35) & (load[1:-1] < 10) & (load[:-2] < 10)
    valid = z["active"][H:] & (z["pos"][:-H, :, 0] > 1.6) & (z["pos"][:-H, :, 0] < 6.4)
    t, j = np.nonzero(valid)
    contact = strike[t + 1, j].any(1) | strike[t + 2, j].any(1)
    pool = []
    for kind in range(6):
        for group in [contact, ~contact]:
            ids = np.flatnonzero((j % 6 == kind) & group)
            take = rng.choice(ids, n // 12, replace=len(ids) < n // 12)
            pool.append(np.stack((t[take], j[take]), 1))
    return rng.permutation(np.concatenate(pool))


@torch.no_grad()
def collect(step, split):
    batches = 16 if split == "train" else 4
    rng = np.random.default_rng(78000 + step + batches)
    directory = SOURCE
    if split == "holdout":
        directory = SOURCE.parent / "m7_1b"
        _, _, e, geo, _ = setup(step, "test", 2 * N, rows=[5, 12, 18], seed=714)
    else:
        _, _, e, geo, _ = setup(step, split, 2 * N)
    labels = ContactLabels(e)
    e.contact_observer = labels
    with np.load(directory / f"{split}_{step}.npz") as z:
        ids = indices(z, batches * N, rng)
        raw, prev, target, origins = [
            torch.tensor(z[k], device=e.device)
            for k in ("raw", "prev", "target", "origins")
        ]
        kinds = z["kinds"][:6]
        seeds = z["seeds"]
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    rows = []
    for block in np.split(ids, batches):
        t, j = torch.tensor(block, device=e.device).T

        def pair(v):
            return v.repeat_interleave(2, 0)

        x = pair(raw[t, j])
        e.origins.copy_(pair(origins[j]))
        e.qpos.copy_(x[:, :36])
        e.qvel.copy_(x[:, 36:])
        e.steps.copy_(pair(t))
        e.ctrl.copy_(e.joints.controls(pair(prev[t, j])))
        warm.zero_()
        d = torch.tensor(rng.normal(size=(N, 29)), device=e.device, dtype=x.dtype)
        d[: N // 2, 12:] = 0
        d = torch.nn.functional.normalize(d) * 0.08
        pulse = torch.stack((d, -d), 1).flatten(0, 1)
        seq = []
        for i in range(H):
            a = 4 * (pair(target[t + i, j]) - e.joints.default) + pulse * float(
                np.sin(np.pi * (i + 1) / 9)
            )
            labels.begin(geo, unpack(e.state()))
            y, u, *_ = e.step(a)
            w = labels.integrated()
            assert (w[..., :3] / CONTROL_DT - e.foot_forces.mean(1)).abs().quantile(
                0.99
            ) < 0.1
            seq.append(torch.cat((u, y[:, 36:], w.flatten(1)), 1))
        rows.append(torch.stack(seq, 1).view(N, 2, H, -1).cpu().numpy())
    y = np.concatenate(rows)
    assert np.isfinite(y).all()
    t, j = ids.T
    np.savez(
        ROOT / f"{split}_{step}.npz",
        ids=ids,
        kinds=kinds,
        seeds=seeds,
        raw=raw[t, j].cpu().numpy(),
        prev=prev[t, j].cpu().numpy(),
        target=y[..., :29],
        vel=y[..., 29:64],
        impulse=y[..., 64:].reshape(*y.shape[:3], 2, 6),
    )
    print(step, split, len(ids), len(np.unique(ids, axis=0)), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    for step in STEPS:
        for split in ["train", "test"]:
            collect(step, split)
            gc.collect()
            torch.cuda.empty_cache()
