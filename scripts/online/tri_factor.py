"""Frozen full-route 2x2 FPM experiment with restorable normal trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.low_step import StepActor
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from scripts.online.tri_analyze import save
from scripts.online.tri_probe import act

MODES = ("normal", "repeat", "coord", "query", "nominal", "swap")
SHA = "097382c7bf5fdef009908c77f8ad6ce94a6b9092820de482509a1e398effe488"


def load(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("D8500 required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cp = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    actor = StepActor(cp["config"]).float().cuda().eval()
    actor.load_state_dict(cp["ema"])
    return cp, actor


def environment(cp, row, count, seed, imagine=False):
    cfg = cp["config"]
    atlas = TerrainCourse(
        stage_specs("D", "validation", [row], box_layout="v2"),
        pit_floor=cfg["pit_floor"],
    )
    return course_environment(cp, atlas, count, seed, imagine)


def course_environment(cp, atlas, count, seed, imagine, *, horizon=32):
    cfg = cp["config"]
    e = TerrainG1(count, cfg, atlas, max_steps=1050, seed=seed)
    geo = CourseGeometry(e.model, e.device, e.surface)
    if imagine:
        geo.configure_world(cfg, atlas)
    sensor = GpuCourseDepth(
        atlas,
        count,
        e.device,
        replay_capacity=0,
        representation="H",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        mark_unknown=True,
        **({"actor_batch": count, "horizon": horizon} if imagine else {}),
    )
    sensor.fpm_active.fill_(True)
    return e, geo, sensor


def cross(raw, fixed, nominal, live):
    # fixed contains only query and nominal arms. Cycle coordinates among live swap environments.
    y = raw.clone().view(len(MODES), -1, 2, 51)
    y[2, :, :, :2] = nominal
    y[3, :, :, 2:] = fixed[0, :, :, 2:]
    y[4] = fixed[1]
    ids = live.nonzero().flatten()
    y[5, ids, :, :2] = y[5, ids.roll(1), :, :2]
    return y.view_as(raw)


def run(cp, actor, row, args, *, make_env=environment):
    n = 6 * args.repeats
    modes = MODES[:1] if args.baseline_only else MODES
    count = n * len(modes)
    e, geo, sensor = make_env(cp, row, count, args.seed)
    for b in (e.qpos, e.qvel, e.ctrl):
        b[n:] = b[:n].repeat(len(modes) - 1, 1)
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    history = e.qpos.new_zeros(count, HISTORY, FRAME)
    active = torch.ones_like(e.steps, dtype=torch.bool)
    passed, fallen, exited = [torch.zeros_like(active) for _ in range(3)]
    duration = torch.zeros_like(e.steps)
    valid, far, slip, stance, edge = [e.qpos.new_zeros(count) for _ in range(5)]
    logs = []
    ix = slice(3 * n, 5 * n)
    for tick in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        history = torch.cat(
            (history[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        x = scan
        if not args.baseline_only:
            sensor.fpm_active.fill_(False)
            recent = sensor.sequence[ix, None] - sensor.lag
            slots = sensor.rows[ix, None] * sensor.capacity + recent % sensor.capacity
            fixed = sensor.features(
                unpack(raw[ix]), slots.masked_fill(recent < 0, -1).int()
            )[0]
            sensor.fpm_active.fill_(True)
            x = cross(scan, fixed.view(2, n, 2, 51), sensor.nominal, active[5 * n :])
        valid += active * (x.view(count, 2, 51)[:, :, 2:] != 2).float().mean((1, 2))
        u = act(actor, history, e.steps[:, None] >= lag, geo.command(unpack(raw)), x)
        logs.append(
            (
                raw[:n].clone(),
                prev[:n].clone(),
                warm[:n].clone(),
                scan[:n].clone(),
                active[:n].clone(),
            )
        )
        nxt, target, failed, done = e.step(u)
        logs[-1] += (target[:n].clone(),)
        motion = e.feedback_reward.foot_motion(unpack(nxt))
        loaded = (e.loads[:, -1] >= 35) & active[:, None]
        stance += loaded.sum(1)
        slip += (motion[2][:, :, :2].norm(dim=-1) * loaded).sum(1)
        edge -= active * e.feedback_reward.hiking_reward(motion)
        duration += active.long()
        far = torch.where(active, torch.maximum(far, nxt[:, 0] - e.origins[:, 0]), far)
        passed |= active & e.passed
        fallen |= active & e.fallen
        exited |= active & e.exited
        active &= ~(failed | done)
        if tick % 250 == 0:
            print(row, tick, int(active.sum()), flush=True)
        if not active.any():
            break
    z = {
        k: torch.stack(v).cpu().numpy()
        for k, v in zip(
            ("state", "prev", "warm", "scan", "active", "target"),
            zip(*logs),
            strict=True,
        )
    }
    if not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("Non-finite trace")
    np.savez(args.out / f"row{row}.npz", **z)
    records = []
    for i in range(count):
        records.append(
            {
                "row": row,
                "kind": e.atlas.specs[i % 6][1].kind,
                "trial": (i % n) // 6,
                "mode": modes[i // n],
                "passed": int(passed[i]),
                "fell": int(fallen[i]),
                "exited": int(exited[i]),
                "steps": int(duration[i]),
                "far": float(far[i]),
                "valid": float(valid[i] / duration[i]),
                "loaded_speed": float(slip[i] / stance[i].clamp_min(1)),
                "edge_per_s": float(edge[i] / (0.02 * duration[i])),
            }
        )
    save(args.out / f"row{row}.csv", records)
    print(row, passed.view(-1, n).sum(1).tolist(), flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument(
        "--baseline-only",
        action="store_true",
        help="Record unmodified routes for independent branch evaluation",
    )
    args = p.parse_args()
    torch.manual_seed(args.seed)
    cp, actor = load(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "protocol.json").write_text(
        json.dumps(
            {
                **vars(args),
                "sha256": SHA,
                "modes": MODES[:1] if args.baseline_only else MODES,
            },
            default=str,
            indent=2,
        )
    )
    for row in args.rows:
        run(cp, actor, row, args)


if __name__ == "__main__":
    main()
