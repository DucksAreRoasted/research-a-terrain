"""Matched D8500 and FPM-free routes from reset with separate causal sensors."""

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
from research_a.online.tri_goals import PhaseGoals, ReactiveGoals
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_probe import act


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--row", type=int, default=9)
    p.add_argument(
        "--guarded",
        action="store_true",
        help="Compare bounded corrections against the same clock",
    )
    args = p.parse_args()
    cp, actor = load(args.checkpoint)
    cfg = cp["config"]
    atlas = TerrainCourse(
        stage_specs("D", "validation", [args.row], box_layout="v2"),
        pit_floor=cfg["pit_floor"],
    )
    n = len(atlas.tiles) * 4
    modes = ("d8500", "old_control", "phase", "phase_control")
    if args.guarded:
        modes = ("phase", "guarded_control")
    count = n * len(modes)
    e = TerrainG1(count, cfg, atlas, max_steps=1050, seed=111)
    for x in (e.qpos, e.qvel, e.ctrl):
        x[n:] = x[:n].repeat(len(modes) - 1, 1)
    geo = CourseGeometry(e.model, e.device, e.surface)
    sensors = []
    for mode in modes:
        if mode == "d8500":
            options = {"fpm_online": True, "fpm_weights": cp["fpm"]}
        else:
            policy = (
                ReactiveGoals(n, e.device)
                if mode == "old_control"
                else PhaseGoals(n, e.device, guarded=mode == "guarded_control")
            )
            options = {"goal_policy": policy}
        sensor = GpuCourseDepth(
            atlas,
            n,
            e.device,
            replay_capacity=0,
            query_layout="tgi",
            command=geo.command,
            mark_unknown=True,
            forward_stride=cfg["forward_stride"],
            **options,
        )
        if mode == "d8500":
            sensor.fpm_active.fill_(True)
        else:
            assert sensor.predictor is None
        sensors.append(sensor)
    hist = e.qpos.new_zeros(count, HISTORY, FRAME)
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
        actions = []
        for arm, (mode, sensor) in enumerate(zip(modes, sensors, strict=True)):
            ix = slice(arm * n, (arm + 1) * n)
            goals = sensor.goal_policy
            if tick and goals is not None:
                goals.advance(e.loads[ix, -1])
            scan = sensor.observe(raw[ix], e.steps[ix], e.episode[ix], tick)
            action = act(
                actor,
                hist[ix],
                e.steps[ix, None] >= lag,
                geo.command(unpack(raw[ix])),
                scan,
            )
            if mode.endswith("_control"):
                shifted = goals.shift != 0
                if isinstance(goals, PhaseGoals):
                    shifted |= goals.side_shift != 0
                events[ix] += active[ix] * ((goals.age == 0) & shifted).sum(1)
                action = goals.apply(e.joints, action)
            actions.append(action)
        u = torch.cat(actions)
        nxt, _, failed, done = e.step(u)
        far = torch.where(active, torch.maximum(far, nxt[:, 0] - e.origins[:, 0]), far)
        passed |= active & e.passed
        fallen |= active & e.fallen
        active &= ~(failed | done)
        if tick % 100 == 99:
            print(
                "tick",
                tick + 1,
                "active",
                active.view(-1, n).sum(1).tolist(),
                flush=True,
            )
        if not active.any():
            break
    records = [
        {
            "kind": atlas.specs[i % 6][1].kind,
            "trial": i % n // 6,
            "mode": modes[i // n],
            "passed": bool(passed[i]),
            "fell": bool(fallen[i]),
            "far": float(far[i]),
            "corrections": int(events[i]),
        }
        for i in range(count)
    ]
    print(passed.view(-1, n).sum(1), far.view(-1, n).mean(1), events.view(-1, n).sum(1))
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
