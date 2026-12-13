"""Randomized physics test at the first B-generated, load-confirmed foot transfer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_replay_gait import touchdowns
from probe_exploration_noise import CorrelatedNoise
from probe_flat_exploration import setup
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.terrain_course import TerrainCourse, stage_specs

ENROLL = 250
FOLLOW = (50, 100)


class RecoveryNoise:
    def __init__(self, env, seed):
        self.env = env
        self.episode = env.episode.clone()
        rng = torch.Generator(device=env.device).manual_seed(seed)
        self.stop = (
            torch.randperm(env.num_envs, device=env.device, generator=rng)
            < env.num_envs // 2
        )
        self.correlate = CorrelatedNoise(0.90)
        self.onset = torch.full_like(env.steps, -1)
        self.last_off = torch.zeros(
            (env.num_envs, 2), device=env.device, dtype=torch.bool
        )
        self.last_on = torch.zeros_like(self.last_off)
        self.armed = torch.zeros_like(self.last_off)

    def __call__(self, eps, steps):
        # Decide the next action using only forces from completed physics transitions.
        colored = self.correlate(eps, steps)
        fz = self.env.foot_forces[..., 2].mean(1)
        loaded = fz >= 35
        off = (fz <= 10) & loaded.flip([-1])
        first_live = (self.env.episode == self.episode) & (steps > 0)
        self.armed |= self.last_off & off & first_live[:, None]
        hits = self.armed & loaded & self.last_on & first_live[:, None]
        self.armed &= ~hits
        new = (hits.sum(-1) == 1) & (self.onset < 0) & (steps <= ENROLL)
        self.onset = torch.where(new, steps, self.onset)
        self.last_off = off & first_live[:, None]
        self.last_on = loaded & first_live[:, None]
        return colored.masked_fill(
            ((self.onset >= 0) & self.stop & first_live)[:, None], 0
        )


@torch.no_grad()
def run(cp, atlas, seed, worlds, trajectory_path=None):
    steps = ENROLL + max(FOLLOW)
    collector, _, digest = setup(
        cp, cp, atlas, seed, worlds, False, amplitude=0.40, steps=steps
    )
    intervention = RecoveryNoise(collector.env, seed + 10000)
    collector.collect(steps, update_norm=False, filter_noise=intervention)
    d = collector.replay.data
    first = d["episode"] == d["episode"][:1]
    hits = touchdowns(
        {
            **{k: d[k] for k in ("episode", "step", "fallen", "timeout")},
            "fz": d["foot_force"][..., 2],
        }
    )
    hits = hits & ~hits.all(-1, keepdim=True)
    # Terminal contacts have no subsequent action in the episode and cannot be enrolled.
    candidate = hits.any(-1) & first & ~(d["fallen"] | d["timeout"])
    expected = torch.where(
        candidate[:ENROLL].any(0), candidate[:ENROLL].long().argmax(0) + 1, -1
    )
    torch.testing.assert_close(expected, intervention.onset)
    records = []
    for i in torch.where(expected >= 0)[0].tolist():
        t = int(expected[i])
        row = {
            "seed": seed,
            "world": i,
            "action": "stop" if intervention.stop[i] else "continue",
            "onset": t,
            "foot": int(hits[t - 1, i].nonzero()[0, 0]),
            "start_x": float(d["state"][t, i, 0]),
        }
        for h in FOLLOW:
            last = t + h - 1
            alive = bool(first[last, i] & ~(d["fallen"] | d["timeout"])[last, i])
            distance = (
                float(d["next_state"][last, i, 0] - d["state"][t, i, 0])
                if alive
                else None
            )
            more = (hits[t : t + h, i] & first[t : t + h, i, None]).any(0)
            row[str(h)] = {
                "alive": alive,
                "dx_m": distance,
                "alive_and_forward": alive and distance >= 0.30 * h * 0.02,
                "alive_and_opposite_onset": alive and bool(more[1 - row["foot"]]),
            }
        records.append(row)
    if trajectory_path is not None:
        # Each row starts at the actual reset and ends at the earlier of a
        # terminal transition and the full follow-up. Never splice reset states.
        indices = []
        offsets = [0]
        for row in records:
            i = row["world"]
            end = min(int(first[:, i].sum()), row["onset"] + max(FOLLOW))
            indices.extend((t, i) for t in range(end))
            offsets.append(len(indices))
        coords = torch.tensor(
            indices, device=collector.env.device, dtype=torch.long
        ).reshape(-1, 2)
        t, world = coords.T
        fields = (
            "state",
            "next_state",
            "previous",
            "target",
            "action",
            "next_contact",
            "foot_force",
            "fallen",
            "timeout",
            "command",
        )
        np.savez_compressed(
            trajectory_path,
            offsets=offsets,
            worlds=[r["world"] for r in records],
            onsets=[r["onset"] for r in records],
            stop=[r["action"] == "stop" for r in records],
            **{k: d[k][t, world].cpu().numpy() for k in fields},
        )
    return records, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[2309, 2310, 2311, 2312])
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--record-trajectories", action="store_true")
    args = p.parse_args()
    if args.worlds < 2 or args.worlds % 2 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use an even world count and distinct physics seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    cp = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    k, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(k, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    result = []
    initial = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        rows, initial[seed] = run(
            cp,
            atlas,
            seed,
            args.worlds,
            args.output / f"trajectory_{seed}.npz"
            if args.record_trajectories
            else None,
        )
        result.extend(rows)
        print(seed, len(rows), flush=True)
    summary = {}
    for action in ("stop", "continue"):
        arm = [r for r in result if r["action"] == action]
        summary[action] = {
            "assigned": len(args.seeds) * args.worlds // 2,
            "enrolled": len(arm),
            "horizons": {
                h: {
                    k: sum(r[str(h)][k] for r in arm)
                    for k in ("alive", "alive_and_forward", "alive_and_opposite_onset")
                }
                for h in FOLLOW
            },
        }
    (args.output / "episodes.json").write_text(
        json.dumps(result, allow_nan=False) + "\n"
    )
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
                "initial_sha256": initial,
                "summary": summary,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
