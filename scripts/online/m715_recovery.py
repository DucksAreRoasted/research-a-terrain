"""Stress test on new M7.11 failures. Retrospective trigger, prospective action choice."""

import gc

import numpy as np
import pandas as pd
import torch
import warp as wp
from m714_capture import actors, env, frame, routes, unpack
from m714_fork import run
from m715_noise import OUT

HARD = [("unseen", d, seed) for d, seed in [(0.96, 7161), (0.98, 7162), (0.99, 7163)]]


@torch.no_grad()
def capture(source, *, directory=OUT, lane_group=None):
    seed = source[2]
    cp, base, e, _, s = env(source)
    actor = actors(cp, base)[1]
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    active = torch.ones(144, dtype=torch.bool, device=e.device)
    parked = e.qpos.clone()
    stop = torch.zeros_like(e.steps)
    rec = {}
    for t in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        obs = frame(unpack(raw), e.joints.default, prev)
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        w = warm.clone()
        _, _, bad, end = e.step(act.clamp(-10, 10))
        for k, v in [
            ("raw", raw),
            ("cmd", cmd),
            ("act", act),
            ("prev", prev),
            ("load", e.loads.mean(1)),
            ("warm", w),
        ]:
            if k not in rec:
                rec[k] = v.new_empty(1050, *v.shape)
            rec[k][t].copy_(v)
        stop[active & bad] = t + 1
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    ends = stop.cpu().numpy()
    pool = np.flatnonzero(ends > 80)
    ids = np.random.default_rng(seed).permutation(pool)[:12]
    print(seed, "failures", len(pool), "cases", len(ids), flush=True)
    kinds = [cfg.kind for _, cfg in e.atlas.specs]
    rows = []
    for j, lane in enumerate(ids):
        for w, lead in enumerate((75, 50)):
            at = (ends[lane] - lead) // 5 * 5
            rows.append([j, lane, kinds[lane % 6], True, True, w, at, ends[lane] - at])
    pd.DataFrame(
        rows, columns=["j", "lane", "kind", "reg", "matched", "window", "start", "lead"]
    ).to_csv(directory / f"{seed}.csv", index=False)
    np.savez(
        directory / f"{seed}.npz",
        **{k: v[:, ids].cpu().numpy() for k, v in rec.items()},
        route=e.route[ids].cpu().numpy(),
        origins=e.origins[ids].cpu().numpy(),
    )


if __name__ == "__main__":
    for source in HARD:
        capture(source)
        for n in [0, 12]:
            gc.collect()
            torch.cuda.empty_cache()
            run(source, particles=n, directory=OUT)
