"""Physically test a smooth return from self-generated landing targets to the frozen policy."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from audit_recovery_steps import foot_trace
from evaluate_gait_forks import place_recovery, recovery_rows
from probe_flat_exploration import setup
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.recovery_starts import describe_transfer, is_forward_step
from research_a.online.terrain_course import TerrainCourse, stage_specs


class LandingActions:
    def __init__(self, collector, ramp, explore):
        self.base = collector.actor
        self.collector = collector
        self.ramp = ramp
        self.explore = explore
        e = collector.env
        if not self.base.tgi_optim or not self.base.linear_actions:
            raise ValueError("Expected the TGI linear joint target map")
        self.previous = e.joints.from_controls(e.ctrl).clone()
        self.initial_action = (self.previous - e.joints.default) / 0.25
        self.colored = torch.zeros_like(self.previous)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def noise(self, eps, steps):
        t = self.collector.replay.count
        if self.explore and t < 32:
            self.colored = (
                eps if t == 0 else 0.90 * self.colored + math.sqrt(1 - 0.90**2) * eps
            )
            return (1.6 / self.base.action_noise) * self.colored
        return eps

    def transform(self, sample):
        action = self.base.transform(sample)
        t = self.collector.replay.count
        if t < self.ramp:
            return torch.lerp(self.initial_action, action, t / self.ramp)
        return action


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "bank", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--record",
        action="store_true",
        help="Save measured second-step poses and their paired baseline for replay",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[4201, 4202, 4203, 4204])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cp, bank = [
        torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        for path in (args.policy, args.bank)
    ]
    if bank["manifest"].get("event_definition") != "forward_footstep" or len(
        set(args.seeds)
    ) != len(args.seeds):
        p.error("Expected geometric landing bank and unique noise seeds")
    key, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    results = {}
    hashes = {}
    for seed in args.seeds:
        baseline = None
        for ramp, explore in ((0, False), (10, False), (0, True), (10, True)):
            name = f"ramp_{ramp}_explore_{int(explore)}"
            torch.manual_seed(4201)
            c, _, _ = setup(
                cp, cp, atlas, 4201, len(bank["states"]["world"]), False, amplitude=0.08
            )
            c.generator.manual_seed(seed + 1)
            initial = place_recovery(c, bank, 4201)
            if hashes.setdefault(seed, initial) != initial:
                raise ValueError("Different transplant within a noise-seed pair")
            policy = LandingActions(c, ramp, explore)
            c.actor = policy
            c.collect(250, update_norm=False, filter_noise=policy.noise)
            d = c.replay.data
            rows = recovery_rows(c, bank)
            if ramp:
                torch.testing.assert_close(
                    d["target"][0], policy.previous, atol=1e-6, rtol=0
                )
            jump = (d["target"][0] - policy.previous).abs()
            for i, r in enumerate(rows):
                r.update(
                    noise_seed=seed,
                    initial_target_mae_rad=float(jump[i].mean()),
                    max_initial_target_change_rad=float(jump[i].max()),
                )
            if args.record:
                poses = (
                    torch.cat((d["state"][:1, :, :36], d["next_state"][:, :, :36]))
                    .cpu()
                    .numpy()
                )
                loads = d["foot_force"][..., 2].cpu().numpy()
                if not ramp and not explore:
                    baseline = (poses, [round(r["duration_s"] * 50) for r in rows])
                for i, row in enumerate(rows):
                    tick = row["verified_opposite_tick"]
                    if tick is None:
                        continue
                    other = 1 - row["foot"]
                    trace = foot_trace(
                        c.env.model,
                        poses[: tick + 1, i],
                        other,
                        np.asarray(atlas.origins[0]),
                    )
                    event = describe_transfer(loads[:tick, i], trace, other)
                    assert is_forward_step(event)
                    row["opposite_step_geometry"] = event
                    row["pose_file"] = f"{name}_{seed}_{i}.npz"
                    length = round(row["duration_s"] * 50)
                    np.savez_compressed(
                        args.output / row["pose_file"],
                        baseline=baseline[0][: baseline[1][i] + 1, i],
                        candidate=poses[: length + 1, i],
                        loads=loads[:length, i],
                    )
            results.setdefault(name, []).extend(rows)
            print(
                seed,
                name,
                sum(r["verified_opposite_tick"] is not None for r in rows),
                sum(r["250"]["walk_with_verified_step"] for r in rows),
                flush=True,
            )
            c.actor = policy.base
            del policy, c
    summary = {
        "policy_sha256": checkpoint_sha256(args.policy),
        "bank_sha256": checkpoint_sha256(args.bank),
        "initial_sha256": hashes,
        "seeds": args.seeds,
        "arms": {},
    }
    for name, rows in results.items():
        raw = gzip.compress(
            (json.dumps(rows, allow_nan=False) + "\n").encode(), mtime=0
        )
        (args.output / (name + ".json.gz")).write_bytes(raw)
        summary["arms"][name] = {
            "trajectories": len(rows),
            "distinct_starts": len(bank["states"]["world"]),
            "verified_opposite_step": sum(
                r["verified_opposite_tick"] is not None for r in rows
            ),
            "distinct_starts_with_verified_step": len(
                {
                    (r["source_seed"], r["source_world"])
                    for r in rows
                    if r["verified_opposite_tick"] is not None
                }
            ),
            "survived_2s": sum(r["100"]["survived"] for r in rows),
            "walked_5s": sum(r["250"]["walk_with_verified_step"] for r in rows),
            "median_initial_target_mae_rad": float(
                torch.tensor([r["initial_target_mae_rad"] for r in rows]).quantile(0.5)
            ),
            "rows_sha256": hashlib.sha256(raw).hexdigest(),
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
