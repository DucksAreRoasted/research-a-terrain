"""Frozen D8500 full-course evaluation. One matched reset per observation arm."""

import argparse
import csv
import hashlib
import json
from collections import deque
from pathlib import Path

import torch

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
from scripts.online.tri_probe import act, modify

MODES = (
    "normal",
    "repeat",
    "flat",
    "zero",
    "shuffle",
    "mean",
    "fill",
    "coord",
    "nominal",
    "lag5",
    "lag15",
    "height15",
)


def intervene(raw, nominal, perm, buffer):
    # [arm, reset, foot, (x,y,h*49)]. Never feed manipulated scans back into PSTM.
    x = raw.clone()
    buffer.append(raw[-3:].clone())
    for i, mode in enumerate(MODES):
        if mode in ("zero", "flat", "shuffle"):
            x[i] = modify(raw[i], perm, mode)
    y = x.view(len(MODES), -1, 2, 51)
    for mode in ("mean", "fill"):
        h = y[MODES.index(mode), :, :, 2:]
        unknown = h == 2
        avg = h.masked_fill(unknown, 0).sum(-1, keepdim=True) / (~unknown).sum(
            -1, keepdim=True
        ).clamp_min(1)
        h.copy_(torch.where(unknown if mode == "fill" else ~unknown, avg, h))
    y[MODES.index("coord"), :, :, :2] = nominal
    x[-3] = buffer[max(0, len(buffer) - 6)][0]
    x[-2] = buffer[0][1]
    y[-1, :, :, 2:] = buffer[0][2].view(-1, 2, 51)[:, :, 2:]
    return x


def run(cp, a, row, seed, repeats):
    cfg = cp["config"]
    atlas = TerrainCourse(
        stage_specs(cfg.get("transfer_stage"), "validation", [row], box_layout="v2"),
        pit_floor=cfg["pit_floor"],
    )
    n = len(atlas.tiles) * repeats
    N = len(MODES) * n
    e = TerrainG1(N, cfg, atlas, max_steps=1050, seed=seed)
    for b in (e.qpos, e.qvel, e.ctrl):
        b[n:] = b[:n].repeat(len(MODES) - 1, 1)
    geo = CourseGeometry(e.model, e.device, e.surface)
    sensor = GpuCourseDepth(
        atlas,
        N,
        e.device,
        replay_capacity=0,
        representation="H",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(True)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    hist = e.qpos.new_zeros(N, HISTORY, FRAME)
    perm = torch.rand(2, 49, generator=torch.Generator().manual_seed(seed)).to(e.device)
    active = torch.ones_like(e.steps, dtype=torch.bool)
    passed, fallen, exited = [torch.zeros_like(active) for _ in range(3)]
    duration = torch.zeros_like(e.steps)
    far, speed, valid = [torch.zeros_like(e.qpos[:, 0]) for _ in range(3)]
    delay = deque(maxlen=16)
    j = MODES.index("nominal") * n
    ix = slice(j, j + n)
    for tick in range(1050):
        state = e.state()
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            (hist[:, 1:], proprioception(state, e.joints.default, prev)[:, None]), 1
        )
        raw = sensor.observe(state, e.steps, e.episode, tick)
        sensor.fpm_active.fill_(False)
        recent = sensor.sequence[ix, None] - sensor.lag
        slots = sensor.rows[ix, None] * sensor.capacity + recent % sensor.capacity
        raw[ix] = sensor.features(
            unpack(state[ix]), slots.masked_fill(recent < 0, -1).int()
        )[0]
        sensor.fpm_active.fill_(True)
        valid += active * (raw.view(N, 2, 51)[:, :, 2:] != 2.0).float().mean((1, 2))
        scan = intervene(raw.view(len(MODES), n, -1), sensor.nominal, perm, delay).view(
            N, -1
        )
        u = act(a, hist, e.steps[:, None] >= lag, geo.command(unpack(state)), scan)
        nxt, _, failed, done = e.step(u)
        duration += active.long()
        far = torch.where(active, torch.maximum(far, nxt[:, 0] - e.origins[:, 0]), far)
        speed += torch.where(active, (nxt[:, 36] - geo.nominal[0]).abs(), 0.0)
        passed |= active & e.passed
        fallen |= active & e.fallen
        exited |= active & e.exited
        active &= ~(failed | done)
        if not active.any():
            break
    for i in range(N):
        yield {
            "row": row,
            "kind": atlas.specs[i % len(atlas.tiles)][1].kind,
            "trial": (i % n) // len(atlas.tiles),
            "mode": MODES[i // n],
            "passed": int(passed[i]),
            "fell": int(fallen[i]),
            "exited": int(exited[i]),
            "steps": int(duration[i]),
            "far_m": float(far[i]),
            "mae_mps": float(speed[i] / duration[i]),
            "valid_frac": float(valid[i] / duration[i]),
        }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    p.add_argument("--repeats", type=int, default=4)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cp = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    cfg = cp["config"]
    if (
        cp["round"] != 8500
        or cfg["scan_source"] != "pstm"
        or cfg["representation"] != "H"
        or not cp["fpm_active"]
    ):
        raise ValueError("Requires active H-only PSTM D8500")
    a = StepActor(cfg).float().cuda().eval()
    a.load_state_dict(cp["ema"])
    args.out.mkdir(parents=True, exist_ok=False)
    with args.checkpoint.open("rb") as f:
        meta = {
            **vars(args),
            "modes": MODES,
            "hash": hashlib.file_digest(f, "sha256").hexdigest(),
        }
    (args.out / "protocol.json").write_text(json.dumps(meta, default=str, indent=2))
    for row in args.rows:
        results = list(run(cp, a, row, args.seed, args.repeats))
        with (args.out / f"row{row}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=results[0])
            w.writeheader()
            w.writerows(results)
        print(
            "row",
            row,
            {k: sum(x["passed"] for x in results if x["mode"] == k) for k in MODES},
            flush=True,
        )


if __name__ == "__main__":
    main()
