"""Frozen-policy M7.1 collection. Independent train and unseen test atlases."""

import time
from pathlib import Path

import numpy as np
import torch
from m7_continuity import (
    STEPS,
    WEIGHTS,
    CourseGeometry,
    GpuCourseDepth,
    TerrainCourse,
    TerrainG1,
    load_policy,
    physical,
    proprioception,
    routes,
    stack,
    stage_specs,
    unpack,
)

from research_a.online.contact_labels import ContactLabels
from research_a.robots.g1 import CONTROL_DT

OUT = Path("results/btp/m7_1")
ROWS = {"train": [2, 6, 10], "test": [6, 13, 19]}


def setup(step, split, n=72, branch=False, *, rows=None, seed=None, specs=None):
    cp = torch.load(
        WEIGHTS / f"weights_{step}.pt", map_location="cpu", weights_only=True
    )
    cfg = cp["config"]
    actor, body = load_policy(cp, "cuda")
    atlas = TerrainCourse(
        stage_specs("D", split, ROWS[split] if rows is None else rows, m6=True)
        if specs is None
        else specs,
        pit_floor=True,
    )
    e = TerrainG1(
        n,
        cfg,
        atlas,
        max_steps=1050,
        seed=seed if seed is not None else (711 if split == "train" else 712),
    )
    geo = CourseGeometry(e.model, e.device, e.surface)
    geo.configure_world(cfg, atlas)
    s = GpuCourseDepth(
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
        actor_batch=n if branch else 0,
        horizon=100 if branch else 32,
    )
    s.fpm_active.fill_(True)
    return cp, actor, e, geo, s


@torch.no_grad()
def collect(step, split, *, rows=None, seed=None, output=None):
    _cp, actor, e, geo, s = setup(step, split, rows=rows, seed=seed)
    n = e.num_envs
    labels = ContactLabels(e)
    e.contact_observer = labels
    hist = e.qpos.new_zeros(n, 5, 96)
    lag = torch.arange(4, -1, -1, device=e.device)
    active = torch.ones(n, device=e.device, dtype=torch.bool)
    parked = e.qpos.clone()
    log = []
    start = time.perf_counter()
    for t in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        act = actor.transform(
            actor.mean(hist, e.steps[:, None] >= lag, cmd, scan)
        ).clamp(-10, 10)
        labels.begin(geo, unpack(raw))
        out = e.step(act)
        rec = physical(e, geo, out)
        log.append(
            dict(
                rec,
                raw=raw,
                prev=prev,
                active=active.clone(),
                cmd=cmd,
                post_velocity=out[0][:, 36:42],
                post_orientation=out[0][:, 3:7],
                impulse=labels.integrated(),
                contact=e.foot_forces[:, -1].norm(dim=-1) > 1.0,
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
    check = np.abs(data["impulse"][..., :3] / CONTROL_DT - data["force"])[
        data["active"]
    ]
    print(
        step,
        split,
        "seconds",
        time.perf_counter() - start,
        "frames",
        data["active"].sum(),
        "force diffs",
        np.percentile(check, [95, 99, 100]),
        flush=True,
    )
    assert np.isfinite(check).all() and np.percentile(check, 99) < 0.1
    np.savez(
        output if output is not None else OUT / f"{split}_{step}.npz",
        **data,
        route=e.route.cpu().numpy(),
        origins=e.origins.cpu().numpy(),
        kinds=[c.kind for _, c in e.atlas.specs],
        seeds=[c.seed for _, c in e.atlas.specs],
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for split in ROWS:
        for step in STEPS:
            if not (OUT / f"{split}_{step}.npz").exists():
                collect(step, split)
