"""Paired held-out routes with each policy's own FPM and BTP."""

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate_btp import load_policy
from m720_routes import actors, env, frame, routes, unpack

from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.m8 import push
from research_a.online.progress import Tracker, load_progress


@torch.no_grad()
def run(cp, seed, folder, compare=False):
    copies = 4 if compare else 2
    n = 144
    src = ("unseen", (0.96, 0.98, 0.99, 0.97)[(seed - 1) % 4], seed)
    old, base, e, _, s = env(src, n * copies)
    original = actors(old, base)[1].eval()
    new, body = load_policy(cp, e.device)
    sensor = GpuCourseDepth(
        e.atlas,
        n * copies,
        e.device,
        replay_capacity=0,
        representation="HC",
        forward_stride=cp["config"]["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        btp=body,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(True)
    for value in (e.qpos, e.qvel, e.ctrl, e.route):
        value[n:] = value[:n].repeat(copies - 1, 1)
    assert torch.equal(e.origins[n:], e.origins[:n].repeat(copies - 1, 1))
    parked = e.qpos.clone()
    motion = parked.new_zeros(n, 5, 10)
    active = torch.ones(copies * n, device=e.device, dtype=torch.bool)
    passed = torch.zeros_like(active)
    fail = torch.zeros_like(active)
    steps = torch.zeros_like(e.steps)
    errors = parked.new_zeros(n * copies, 3)
    order = np.roll(np.arange(copies), (seed - 1) % copies)
    groups = [slice(int(i) * n, (int(i) + 1) * n) for i in order]
    a, b = groups[:2]
    if compare:
        c, student_idx = groups[2:]
        init = torch.load(
            "results/btp/m8/initial.pt", map_location="cpu", weights_only=True
        )
        from research_a.online.low_step import StepActor

        student = StepActor(dict(old["config"], m8=True)).to(e.device).eval()
        student.load_state_dict(init["actor"])
        student_motion = torch.zeros_like(motion)
        teacher = Tracker(
            load_progress(Path("results/btp/m720"), "cuda", "m723"), n, e.device
        )
    assert torch.equal(e.state(), e.state()[:n].repeat(copies, 1))
    for t in range(1050):
        raw = e.state()
        state = unpack(raw)
        cmd = routes.command(state, routes.snapshot(e))
        obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        newscan = sensor.observe(raw, e.steps, e.episode, t, command=cmd)
        motion = push(
            motion, obs[b, 38:67], e.loads[b].mean(1) if t else motion.new_zeros(n, 2)
        )
        act = torch.empty_like(e.ctrl)
        act[a] = original.transform(original.mean(obs[a, None], None, cmd[a], scan[a]))
        act[b] = new.transform(new.mean(obs[b, None], None, cmd[b], newscan[b], motion))
        if compare:
            idx = student_idx
            student_motion = push(
                student_motion,
                obs[idx, 38:67],
                e.loads[idx].mean(1) if t else motion.new_zeros(n, 2),
            )
            act[idx] = student.transform(
                student.mean(obs[idx, None], None, cmd[idx], scan[idx], student_motion)
            )
            ref = teacher.step(
                t,
                original,
                obs[c],
                cmd[c],
                scan[c],
                state[5][c],
                e.loads[c].mean(1) if t else motion.new_zeros(n, 2),
            )
            act[c] = original.transform(original.mean(obs[c, None], None, ref, scan[c]))
        r, v, w = state[1], state[3], state[4]
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        cs, sn = yaw.cos(), yaw.sin()
        achieved = torch.stack(
            (
                cs * v[:, 0] + sn * v[:, 1],
                -sn * v[:, 0] + cs * v[:, 1],
                (r[:, 2] * w).sum(1),
            ),
            1,
        )
        errors += (achieved - cmd).abs() * active[:, None]
        _, _, bad, end = e.step(act.clamp(-10, 10))
        steps += active.long()
        passed |= active & e.passed
        fail |= active & bad
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    assert torch.isfinite(e.state()).all()
    d = pd.DataFrame(
        {
            "kind": [cfg.kind for _, cfg in e.atlas.specs] * 24,
            "seed": seed,
            "lane": np.arange(n),
        }
    )
    for k, idx in zip(
        ["base", "m8", "teacher", "distilled"][:copies], groups, strict=True
    ):
        for j, key in enumerate(("forward", "lateral", "yaw")):
            d[k + "_" + key] = (errors[idx, j] / steps[idx]).cpu().numpy()
        d[k] = passed[idx].cpu().numpy()
        d[k + "_fail"] = fail[idx].cpu().numpy()
        d[k + "_ticks"] = steps[idx].cpu().numpy()
    print(seed, d[["base", "m8", "base_fail", "m8_fail"]].sum().tolist(), flush=True)
    d.to_csv(folder / f"{seed}.csv", index=False)


if __name__ == "__main__":
    cp = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
    dest = Path(sys.argv[2])
    dest.mkdir(parents=True, exist_ok=True)
    compare = "--teacher" in sys.argv
    for arg in [v for v in sys.argv[3:] if v != "--teacher"]:
        gc.collect()
        torch.cuda.empty_cache()
        run(cp, int(arg), dest, compare)
