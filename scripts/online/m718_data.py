"""Record the baseline routes and independent teacher/physical forks on new maps."""

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import warp as wp
from m714_capture import actors, env, frame, routes, unpack
from m714_fork import run

ROOT = Path("results/btp/m718")
TEST = [
    ("unseen", v, seed) for seed, v in enumerate((0.96, 0.98, 0.99, 0.97), start=7211)
]


@torch.no_grad()
def rollout(source, student=None):
    seed = source[2]
    cp, base, e, _, s = env(source)
    actor = actors(cp, base)[1]
    actor.eval()
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    active = torch.ones(144, dtype=torch.bool, device=e.device)
    parked = e.qpos.clone()
    start = e.state().clone()
    stop = torch.zeros_like(e.steps)
    passed = torch.zeros_like(active)
    rec = {}
    if student:
        controller = student(e)
    timer = time.perf_counter()
    for t in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        obs = frame(unpack(raw), e.joints.default, prev)
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        if student:
            act = controller(t, actor, obs, cmd, scan, act, active, e)
        else:
            w = warm.clone()
        _, _, bad, end = e.step(act.clamp(-10, 10))
        if not student:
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
        passed |= active & e.passed
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    ends = stop.cpu().numpy()
    kinds = np.array([cfg.kind for _, cfg in e.atlas.specs])
    out = pd.DataFrame(
        {
            "seed": seed,
            "lane": np.arange(144),
            "kind": kinds[np.arange(144) % 6],
            "passed": passed.cpu().numpy(),
            "fail": ends > 0,
        }
    )
    out["timeout"] = ~(out.passed | out.fail)
    print(seed, "student", bool(student), "s", time.perf_counter() - timer, flush=True)
    if student:
        with np.load(ROOT / f"start_{seed}.npz") as data:
            np.testing.assert_array_equal(start.cpu().numpy(), data["raw"])
            np.testing.assert_array_equal(e.route.cpu().numpy(), data["route"])
        out["pulses"] = controller.count.cpu().numpy()
        out.to_csv(ROOT / f"student_{seed}.csv", index=False)
        return
    out.to_csv(ROOT / f"base_{seed}.csv", index=False)
    np.savez(
        ROOT / f"start_{seed}.npz", raw=start.cpu().numpy(), route=e.route.cpu().numpy()
    )
    ids = (
        np.random.default_rng(seed).permutation(np.flatnonzero(ends > 80))[:12].tolist()
    )
    rows = []
    for j, lane in enumerate(ids):
        for window, lead in enumerate((75, 50)):
            at = (ends[lane] - lead) // 5 * 5
            rows.append([j, lane, kinds[lane % 6], True, True, window, at, "hard"])
    # Independently scheduled roots, two per kind before attrition.
    for ix in range(12):
        lane = ix + 12 * (seed - 7211)
        at = 225 + 100 * ((ix // 6 + seed) % 4)
        if ends[lane] and ends[lane] <= at:
            continue
        if lane not in ids:
            ids.append(lane)
        rows.append(
            [ids.index(lane), lane, kinds[lane % 6], True, True, -1, at, "fixed"]
        )
    pd.DataFrame(
        rows,
        columns=["j", "lane", "kind", "reg", "matched", "window", "start", "split"],
    ).to_csv(ROOT / f"{seed}.csv", index=False)
    np.savez(
        ROOT / f"{seed}.npz",
        **{k: v[:, ids].cpu().numpy() for k, v in rec.items()},
        route=e.route[ids].cpu().numpy(),
        origins=e.origins[ids].cpu().numpy(),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for source in TEST:
        seed = source[2]
        if not (ROOT / f"{seed}.npz").exists():
            rollout(source)
        for tag, preview in [("preview45", 45), ("traces", 0)]:
            if not (ROOT / f"{tag}_{seed}.npy").exists():
                gc.collect()
                torch.cuda.empty_cache()
                run(source, directory=ROOT, preview=preview)
