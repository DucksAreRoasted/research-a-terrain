"""Evaluate steering through the existing Actor commands, with optional video traces."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from research_a.online.low_step import StepActor
from research_a.online.staircase import Staircase, steering
from research_a.robots.g1 import CONTROL_DT
from scripts.online.train_staircase import EVAL_SEEDS, evaluate


def pose_at(qpos, index):
    q = qpos[index]
    w, x, y, z = q[3:7]
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return {
        "time_s": index * CONTROL_DT,
        "x_m": float(q[0]),
        "y_m": float(q[1]),
        "yaw_deg": float(yaw),
    }


def annotate(result, trace):
    qpos, levels, active, commands = (
        torch.stack(values).cpu().numpy() for values in zip(*trace, strict=True)
    )
    for row in result["per_episode"]:
        i = row["episode"]
        last = int(np.flatnonzero(active[:, i])[-1])
        pose = qpos[: last + 1, i]
        entry = np.flatnonzero(pose[:, 0] >= 0)
        row["end_frame"] = last
        row["entrance"] = pose_at(pose, int(entry[0])) if entry.size else None
        first = row["tread_1"]
        row["straight_on_tread_1"] = bool(
            first and abs(first["y_m"]) <= 0.1 and abs(first["yaw_deg"]) <= 10
        )
    return {"qpos": qpos, "levels": levels, "active": active, "commands": commands}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=EVAL_SEEDS)
    parser.add_argument("--lateral-gain", type=float, required=True)
    parser.add_argument("--yaw-gain", type=float, required=True)
    parser.add_argument("--lateral-limit", type=float, default=0.10)
    parser.add_argument("--steering-only", action="store_true")
    args = parser.parse_args()
    if args.lateral_gain < 0 or args.yaw_gain < 0 or not 0 < args.lateral_limit <= 0.50:
        parser.error("Use nonnegative gains and a lateral limit in (0, 0.5] m/s")
    args.output.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    actor = StepActor(ck["config"]).cuda().eval().requires_grad_(False)
    actor.load_state_dict(ck["ema"])
    controller = partial(
        steering,
        lateral_gain=args.lateral_gain,
        yaw_gain=args.yaw_gain,
        lateral_limit=args.lateral_limit,
    )
    modes = [("closed_loop", controller)]
    if not args.steering_only:
        modes.insert(0, ("fixed_command", None))
    records = []
    for name, command in modes:
        for seed in args.seeds:
            trace = []
            result = evaluate(
                actor, ck["config"], Staircase(), seed, command_fn=command, trace=trace
            )
            raw = annotate(result, trace)
            np.savez_compressed(args.output / f"{name}_{seed}.npz", **raw)
            row = {"mode": name, **result}
            records.append(row)
            print(
                json.dumps({k: v for k, v in row.items() if k != "per_episode"}),
                flush=True,
            )
    output = {
        "checkpoint": str(args.checkpoint),
        "lateral_gain": args.lateral_gain,
        "yaw_gain": args.yaw_gain,
        "lateral_limit_m_s": args.lateral_limit,
        "yaw_rate_limit_rad_s": 1.0,
        "control_dt_s": CONTROL_DT,
        "straight_tread_1_max_abs_y_m": 0.1,
        "straight_tread_1_max_abs_yaw_deg": 10,
        "evaluations": records,
    }
    (args.output / "evaluations.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
