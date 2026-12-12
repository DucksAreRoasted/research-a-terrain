"""Deterministic five-second flat evaluation for the local PPO pilot."""

import argparse
import json
from pathlib import Path

import torch
from audit_recovery_steps import inspect_rows
from audit_replay_gait import touchdowns
from probe_flat_exploration import setup
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.recovery_starts import is_forward_step
from research_a.online.terrain_course import TerrainCourse, stage_specs


@torch.no_grad()
def evaluate(checkpoint, atlas, seed, worlds):
    c, _, initial = setup(
        checkpoint, checkpoint, atlas, seed, worlds, True, amplitude=0.0
    )
    c.collect(250, update_norm=False)
    return {"initial_sha256": initial, "seed": seed, "outcomes": flat_outcomes(c)}


def flat_outcomes(c):
    worlds = c.env.num_envs
    data = c.replay.data
    first = data["episode"] == data["episode"][:1]
    live = first & ~(data["fallen"] | data["timeout"])
    elapsed = first.sum(dim=0)
    index = torch.arange(worlds, device=elapsed.device)
    end_x = data["next_state"][elapsed - 1, index, 0]
    distance = end_x - data["state"][0, :, 0]
    speed_error = (
        ((data["next_state"][:, :, 36] - data["command"][:, :, 0]).abs() * first).sum(0)
        + (250 - elapsed) * data["command"][0, :, 0].abs()
    ) / 250
    hits = touchdowns({**data, "fz": data["foot_force"][..., 2]})
    hits &= live[..., None] & ~hits.all(-1, keepdim=True)
    ticks, rows = hits.any(-1).nonzero(as_tuple=True)
    geometry = inspect_rows(c, hits, [{"world": rows, "step": ticks + 1}])
    by_world = [[] for _ in range(worlds)]
    for event in geometry:
        by_world[event["world"]].append(event)
    outcomes = []
    for world, events in enumerate(by_world):
        verified = [e for e in events if is_forward_step(e)]
        second = next(
            (e for e in verified[1:] if e["foot"] != verified[0]["foot"]), None
        )
        stable = False
        if second and second["step"] + 25 <= 250:
            t = second["step"] - 1
            advanced = float(
                data["next_state"][t + 25, world, 0] - data["next_state"][t, world, 0]
            )
            stable = (
                bool(live[t + 25, world])
                and advanced > 0
                and any(
                    t + 1 < e["step"] <= t + 26 and e["foot"] != second["foot"]
                    for e in events
                )
            )
        outcomes.append(
            {
                "steps": int(elapsed[world]),
                "survived_5s": bool(live[-1, world]),
                "distance_m": float(distance[world]),
                "speed_mae_mps": float(speed_error[world]),
                "load_confirmations": len(events),
                "verified_steps": len(verified),
                "alternations": sum(a["foot"] != b["foot"] for a, b in zip(verified, verified[1:])),
                "first_verified_tick": verified[0]["step"] if verified else None,
                "second_verified_tick": second["step"] if second else None,
                "stable_second_step": stable,
            }
        )
    return outcomes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cp = torch.load(a.checkpoint, mmap=True, map_location="cpu", weights_only=True)
    key, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    batches = [evaluate(cp, atlas, seed, 128) for seed in (2609, 2610)]
    a.output.write_text(
        json.dumps(
            {
                "checkpoint_sha256": checkpoint_sha256(a.checkpoint),
                "round": cp["round"],
                "batches": batches,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
