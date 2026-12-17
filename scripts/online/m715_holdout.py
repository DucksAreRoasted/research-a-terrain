"""One prospective decision per lane on fresh maps. Never select by future outcome."""

import gc

import numpy as np
import pandas as pd
import torch
import warp as wp
from m714_capture import actors, env, frame, routes, unpack
from m714_fork import run
from m715_noise import OUT

SOURCES = [("unseen", 0.93, 7151), ("unseen", 0.96, 7152), ("unseen", 0.99, 7153)]


@torch.no_grad()
def capture(source, *, directory=OUT, lane_group=None):
    seed = source[2]
    cp, base, e, _, s = env(source)
    actor = actors(cp, base)[1]
    # Keep task and time staggered across maps, using a predetermined lane index.
    lanes = np.arange(24) + (seed - 7151 if lane_group is None else lane_group) * 24
    starts = 225 + 100 * ((lanes // 6 + seed) % 4)
    ids = torch.tensor(lanes, device=e.device)
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    valid = torch.ones(len(lanes), dtype=torch.bool, device=e.device)
    active = torch.ones(144, dtype=torch.bool, device=e.device)
    parked = e.qpos.clone()
    rec = {}
    for t in range(526):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        obs = frame(unpack(raw), e.joints.default, prev)
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        valid &= active[ids] | (torch.tensor(starts, device=e.device) != t)
        w = warm[ids]
        _, _, bad, end = e.step(act.clamp(-10, 10))
        for k, v in [
            ("raw", raw),
            ("cmd", cmd),
            ("act", act),
            ("prev", prev),
            ("load", e.loads.mean(1)),
            ("warm", w),
        ]:
            rec.setdefault(k, []).append(v[ids] if k != "warm" else v)
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    kinds = np.array([cfg.kind for _, cfg in e.atlas.specs])[lanes % 6]
    d = pd.DataFrame(
        {
            "lane": lanes,
            "j": np.arange(24),
            "kind": kinds,
            "start": starts,
            "reg": True,
            "matched": True,
        }
    )
    d = d[valid.cpu().numpy()]
    print(seed, "available", len(d), flush=True)
    d.to_csv(directory / f"{seed}.csv", index=False)
    np.savez(
        directory / f"{seed}.npz",
        **{k: torch.stack(v).cpu().numpy() for k, v in rec.items()},
        route=e.route[ids].cpu().numpy(),
        origins=e.origins[ids].cpu().numpy(),
    )


if __name__ == "__main__":
    for source in SOURCES:
        capture(source)
        for n in [0, 12]:
            gc.collect()
            torch.cuda.empty_cache()
            run(source, directory=OUT, particles=n)
