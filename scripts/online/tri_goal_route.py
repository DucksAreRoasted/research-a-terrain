"""Matched no-FPM routes from reset. Frozen actor, live PSTM, no teacher information."""

import argparse
import json
from pathlib import Path

import torch

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from research_a.online.tri_goals import ReactiveGoals
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_probe import act


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--row", type=int, default=9)
    args = p.parse_args()
    cp, actor = load(args.checkpoint)
    cfg = cp["config"]
    atlas = TerrainCourse(
        stage_specs("D", "validation", [args.row], box_layout="v2"),
        pit_floor=cfg["pit_floor"],
    )
    n = len(atlas.tiles) * 4
    e = TerrainG1(n * 2, cfg, atlas, max_steps=1050, seed=111)
    for x in (e.qpos, e.qvel, e.ctrl):
        x[n:] = x[:n]
    geo = CourseGeometry(e.model, e.device, e.surface)
    goals = ReactiveGoals(2 * n, e.device)
    sensor = GpuCourseDepth(
        atlas,
        2 * n,
        e.device,
        replay_capacity=0,
        query_layout="tgi",
        goal_policy=goals,
        command=geo.command,
        mark_unknown=True,
        forward_stride=cfg["forward_stride"],
    )
    assert sensor.predictor is None
    hist = e.qpos.new_zeros(2 * n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    active = torch.ones_like(e.steps, dtype=torch.bool)
    passed, fallen = [torch.zeros_like(active) for _ in range(2)]
    far = torch.zeros_like(e.qpos[:, 0])
    events = torch.zeros_like(e.steps)
    for tick in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        if tick:
            goals.advance(e.loads[:, -1])
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        events += active * ((goals.age == 0) & (goals.shift != 0)).sum(1)
        u = act(actor, hist, e.steps[:, None] >= lag, geo.command(unpack(raw)), scan)
        u[n:] = goals.apply(e.joints, u)[n:]
        nxt, _, failed, done = e.step(u)
        far = torch.where(active, torch.maximum(far, nxt[:, 0] - e.origins[:, 0]), far)
        passed |= active & e.passed
        fallen |= active & e.fallen
        active &= ~(failed | done)
        if not active.any():
            break
    records = [
        {
            "kind": atlas.specs[i % 6][1].kind,
            "trial": i % n // 6,
            "control": i >= n,
            "passed": bool(passed[i]),
            "fell": bool(fallen[i]),
            "far": float(far[i]),
            "corrections": int(events[i]) if i >= n else 0,
        }
        for i in range(n * 2)
    ]
    print(passed.view(2, n).sum(1), far.view(2, n).mean(1), events[n:].sum())
    with args.out.open("x") as f:
        json.dump(
            {"records": records, "seed": 111, "row": args.row, "source": SHA},
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
