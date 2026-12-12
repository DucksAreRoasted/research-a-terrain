"""Keep first load-confirmed transfers made by the untrained Actor on training flat ground."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp
from audit_replay_gait import touchdowns
from probe_flat_exploration import setup
from probe_transfer_recovery import ENROLL, RecoveryNoise
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.terrain_course import TerrainCourse, stage_specs


@torch.no_grad()
def capture(cp, atlas, seed, worlds):
    torch.manual_seed(seed)
    collector, _, initial = setup(
        cp, cp, atlas, seed, worlds, False, amplitude=0.4, steps=ENROLL + 1
    )
    env = collector.env
    detector = RecoveryNoise(env, seed)
    detector.stop.fill_(False)
    samples = []

    def observe(epsilon, steps):
        colored = detector(epsilon, steps)
        found = (
            (detector.onset == steps) & (steps > 0) & (env.episode == detector.episode)
        )
        ids = found.nonzero().flatten()
        if len(ids):
            pose = env.qpos[ids].clone()
            pose[:, :3] -= env.origins[ids]
            samples.append(
                {
                    "seed": torch.full_like(ids, seed),
                    "world": ids,
                    "step": steps[ids],
                    "qpos_local": pose,
                    "qvel": env.qvel[ids],
                    "ctrl": env.ctrl[ids],
                    "warmstart": wp.to_torch(env.sim.wp_data.qacc_warmstart)[ids],
                    "contact": collector.active[ids],
                }
            )
        return colored

    collector.collect(ENROLL + 1, update_norm=False, filter_noise=observe)
    d = collector.replay.data
    hits = touchdowns(
        {
            **{k: d[k] for k in ("episode", "step", "fallen", "timeout")},
            "fz": d["foot_force"][..., 2],
        }
    )
    candidates = (
        (hits.sum(-1) == 1)
        & ~(d["fallen"] | d["timeout"])
        & (d["episode"] == d["episode"][:1])
    )
    first = torch.where(
        candidates[:ENROLL].any(0), candidates[:ENROLL].long().argmax(0) + 1, -1
    )
    torch.testing.assert_close(first, detector.onset)
    for sample in samples:
        world, step = sample["world"], sample["step"]
        torch.testing.assert_close(step, first[world])
        sample["foot"] = hits[step - 1, world].long().argmax(-1)
        actual = torch.cat((sample["qpos_local"], sample["qvel"]), -1)
        recorded = d["next_state"][step - 1, world].clone()
        recorded[:, :3] -= env.qpos.new_tensor(atlas.origins[0])
        torch.testing.assert_close(actual, recorded, atol=0, rtol=0)
    return collector, hits, samples, initial


def collect(cp, atlas, seed, worlds):
    _, _, samples, initial = capture(cp, atlas, seed, worlds)
    return [{k: v.cpu() for k, v in row.items()} for row in samples], initial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--worlds", type=int, default=256)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.worlds < 2 or args.worlds % 2:
        p.error("Use distinct seeds and an even number of worlds")
    cp = torch.load(args.parent, map_location="cpu", mmap=True, weights_only=True)
    if not cp["config"].get("continuous_course") or cp["restart"]["actor_updates"] != 0:
        p.error("Expected a from-scratch checkpoint before policy updates")
    args.output.mkdir(parents=True, exist_ok=False)
    key, cfg = next(iter(stage_specs("D", "train", cp["run"]["train_rows"])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    samples, initial = [], {}
    for seed in args.seeds:
        rows, initial[seed] = collect(cp, atlas, seed, args.worlds)
        samples.extend(rows)
        print(seed, sum(len(r["world"]) for r in rows), flush=True)
    if not samples:
        raise ValueError("Found no eligible transfers on the training ground")
    entries = {k: torch.cat([r[k] for r in samples]) for k in samples[0]}
    manifest = {
        "parent_sha256": checkpoint_sha256(args.parent),
        "training_tile": key,
        "level": 0,
        "attempts": args.worlds * len(args.seeds),
        "states": len(entries["world"]),
        "left": int((entries["foot"] == 0).sum()),
        "right": int((entries["foot"] == 1).sum()),
        "initial_sha256": initial,
        "std": 0.40,
        "rho": 0.90,
    }
    torch.save({"manifest": manifest, "states": entries}, args.output / "bank.pt")
    manifest["bank_sha256"] = checkpoint_sha256(args.output / "bank.pt")
    (args.output / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
