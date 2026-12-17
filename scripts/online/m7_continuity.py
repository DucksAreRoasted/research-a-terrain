"""Offline M7.0 diagnostic. Never update policy, model or reward."""

from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online import btp_routes as routes
from research_a.online.collector import proprioception
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from scripts.online.evaluate_btp import load_policy

OUT = Path("results/btp/m7_0")
WEIGHTS = OUT.parent / "m6_hard/run"
STEPS = (13000, 16000, 17000)
ROWS = (1, 3, 5, 7, 9)


def setup(step, row, n, branch=False, *, branches=1):
    cp = torch.load(
        WEIGHTS / f"weights_{step}.pt", map_location="cpu", weights_only=True
    )
    cfg = cp["config"]
    actor, body = load_policy(cp, "cuda")
    atlas = TerrainCourse(
        stage_specs("D", "validation", [row], m6=True), pit_floor=True
    )
    e = TerrainG1(n, cfg, atlas, max_steps=1050, seed=111)
    geo = CourseGeometry(e.model, e.device, e.surface)
    if branch:
        geo.configure_world(cfg, atlas)
    sensor = GpuCourseDepth(
        atlas,
        n,
        e.device,
        replay_capacity=0,
        representation="HC",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        btp=body,
        mark_unknown=True,
        actor_batch=n*branches if branch else 0,
        horizon=100 if branch else 32,
    )
    sensor.fpm_active.fill_(True)
    return cp, actor, e, geo, sensor


def physical(e, geo, out):
    nxt, target, bad, _end = out
    st = unpack(nxt)
    foot = geo.points(st).mean(-2) - e.origins[:, None]
    reasons = {}
    e.feedback_reward.termination(st, soft=False, reasons=reasons)
    return {
        "pos": nxt[:, :3] - e.origins,
        "foot": foot,
        "sole": geo.support_fraction(st),
        "load": e.loads.mean(1),
        "hit": e.loads.amax(1),
        "low": e.loads.amin(1),
        "force": e.foot_forces.mean(1),
        "bad": bad,
        "passed": e.passed.clone(),
        "exit": e.exited.clone(),
        "reason": torch.stack(list(reasons.values()), 1),
        "target": target,
    }


def stack(log):
    return {k: torch.stack([a[k] for a in log]).cpu().numpy() for k in log[0]}


@torch.no_grad()
def baseline(step, row):
    _cp, actor, e, geo, s = setup(step, row, 24)
    hist = e.qpos.new_zeros(24, 5, 96)
    lag = torch.arange(4, -1, -1, device=e.device)
    active = torch.ones(24, device=e.device, dtype=torch.bool)
    parked = e.qpos.clone()
    log = []
    for t in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        warm = wp.to_torch(e.sim.wp_data.qacc_warmstart).clone()
        hist = torch.cat(
            (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        act = actor.transform(
            actor.mean(hist, e.steps[:, None] >= lag, cmd, scan)
        ).clamp(-10, 10)
        out = e.step(act)
        rec = physical(e, geo, out)
        log.append(
            dict(
                rec,
                raw=raw,
                prev=prev,
                warm=warm,
                cmd=cmd,
                active=active.clone(),
                act=act,
                scan=scan,
            )
        )
        active &= ~(out[2] | out[3])
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
        if not active.any():
            break
    data = stack(log)
    print(
        step,
        row,
        data["passed"].sum(),
        (data["bad"] & data["active"]).sum(),
        flush=True,
    )
    np.savez(
        OUT / f"{step}_{row}.npz",
        **data,
        route=e.route.cpu().numpy(),
        origins=e.origins.cpu().numpy(),
        kinds=[c.kind for _, c in e.atlas.specs],
    )


if __name__ == "__main__":
    for step in STEPS:
        for row in ROWS:
            if not (OUT / f"{step}_{row}.npz").exists():
                baseline(step, row)
