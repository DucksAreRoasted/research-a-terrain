"""Compare displacement and velocity predictions at measured states in saved development rollouts."""

import argparse
import json
from pathlib import Path

import torch
from summarize_transfer import checkpoint_sha256

from research_a.models.rollout import unpack
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.env import flat_model
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, stage_specs
from research_a.robots.g1 import CONTROL_DT


@torch.no_grad()
def measure(data, geo, model, atlas, steps):
    """Score one-step predictions independently from each recorded physical state."""
    if [r["tile"] for r in data["rows"]] != [r[0] for r in atlas.specs]:
        raise ValueError("Saved positions and evaluation atlas differ")
    length = min(steps, len(data["state"]))
    valid = torch.arange(length)[:, None] < torch.tensor(
        [r["steps"] for r in data["rows"]]
    )
    if not valid.any():
        raise ValueError("No valid physical transitions to compare")
    values = []
    for rows in valid.nonzero().split(128):
        ticks, worlds = rows.T
        start, end = data["state"][ticks, worlds], data["next_state"][ticks, worlds]
        state = unpack(start)
        measured_next = unpack(end)
        pred, _, _ = dynamics_step(
            model,
            geo,
            state,
            data["target"][ticks, worlds],
            data["previous"][ticks, worlds],
        )
        delta = measured_next[0][:, :2] - state[0][:, :2]
        direct = pred[0][:, :2] - state[0][:, :2]
        integrated = CONTROL_DT / 2 * (state[3][:, :2] + pred[3][:, :2])
        measured = CONTROL_DT / 2 * (state[3][:, :2] + measured_next[3][:, :2])
        values.append(
            torch.stack(
                (
                    delta[:, 0],
                    direct[:, 0],
                    integrated[:, 0],
                    (delta - direct).norm(dim=-1),
                    (delta - integrated).norm(dim=-1),
                    (delta - measured).norm(dim=-1),
                ),
                -1,
            )
        )
    samples = torch.cat(values)
    headers = (
        "measured_dx",
        "predicted_dx",
        "integrated_dx",
        "head_planar_error",
        "integrated_planar_error",
        "measured_velocity_planar_error",
    )
    return {
        "transitions": len(samples),
        "mean_m": dict(zip(headers, samples.mean(0).tolist(), strict=True)),
        "p95_m": dict(
            zip(
                headers[3:],
                torch.quantile(samples[:, 3:], 0.95, dim=0).tolist(),
                strict=True,
            )
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("rollouts", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 5, 9])
    args = p.parse_args()
    if args.steps <= 0:
        p.error("--steps must be positive")
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    atlas = TerrainCourse(
        stage_specs("D", "validation", args.rows, box_layout=cp["config"].get("box_layout", "v1")),
        pit_floor=cp["config"]["pit_floor"],
    )
    geo = CourseGeometry(
        flat_model(foot_sensors=True, terrain=atlas, ground_plane=False),
        "cpu",
        atlas.lookup("cpu"),
    )
    geo.configure_world(cp["config"], atlas)
    model = new_model("cpu", cp["config"]).eval()
    model.load_state_dict(cp["model"])
    result = {}
    for path in args.rollouts:
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        result[path.name] = {
            "rollout_sha256": checkpoint_sha256(path),
            **measure(data, geo, model, atlas, args.steps),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
                "rows": args.rows,
                "max_steps": args.steps,
                "results": result,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
