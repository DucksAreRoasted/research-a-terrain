"""Find and replay a G1 policy's own measured forward footsteps on training flat ground."""

import argparse
import gzip
import json
from pathlib import Path

import torch
import warp as wp
from audit_recovery_steps import inspect_rows
from audit_replay_gait import touchdowns
from evaluate_gait_forks import probe_recovery
from probe_exploration_noise import CorrelatedNoise
from probe_flat_exploration import setup
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.recovery_starts import is_forward_step
from research_a.online.terrain_course import TerrainCourse, stage_specs


@torch.no_grad()
def collect_seed(cp, atlas, std, rho, seed, worlds):
    torch.manual_seed(seed)
    collector, _, initial = setup(
        cp, cp, atlas, seed, worlds, False, amplitude=std, steps=251
    )
    env = collector.env
    correlated = CorrelatedNoise(rho)
    warm = []

    def noise(eps, steps):
        warm.append(wp.to_torch(env.sim.wp_data.qacc_warmstart).clone())
        return correlated(eps, steps)

    collector.collect(251, update_norm=False, filter_noise=noise)
    d = collector.replay.data
    hits = touchdowns(
        {
            **{k: d[k] for k in ("step", "episode", "fallen", "timeout")},
            "fz": d["foot_force"][..., 2],
        }
    )
    eligible = (
        (hits.sum(-1) == 1)
        & (d["episode"] == d["episode"][:1])
        & ~(d["timeout"] | d["fallen"])
    )
    t, w = eligible[:250].nonzero(as_tuple=True)
    events = inspect_rows(collector, hits, [{"step": t + 1, "world": w}])
    retained = set()
    keep = []
    for i, row in enumerate(events):
        row.update(seed=seed, qualified=is_forward_step(row))
        chosen = row["qualified"] and row["world"] not in retained
        row["kept"] = chosen
        if chosen:
            keep.append(i)
            retained.add(row["world"])
    if not keep:
        return initial, events, None
    select = torch.tensor(keep, device=env.device)
    step, world = t[select] + 1, w[select]
    assert torch.equal(d["next_state"][step - 1, world], d["state"][step, world])
    pose = d["state"][step, world, :36].clone()
    pose[:, :3] -= env.qpos.new_tensor(atlas.origins[0])
    sample = {
        "seed": torch.full_like(world, seed),
        "world": world,
        "step": step,
        "foot": hits[step - 1, world].long().argmax(-1),
        "qpos_local": pose,
        "qvel": d["state"][step, world, 36:],
        "ctrl": env.joints.controls(d["previous"][step, world]),
        "warmstart": torch.stack(warm)[step, world],
        "contact": d["contact"][step, world],
    }
    return initial, events, {k: v.cpu() for k, v in sample.items()}


def collect_bank(cp, atlas, std, rho, seeds, worlds, folder, parent_hash):
    folder.mkdir()
    records = []
    pieces = []
    initial = {}
    for seed in seeds:
        initial[seed], events, states = collect_seed(cp, atlas, std, rho, seed, worlds)
        records.extend(events)
        if states is not None:
            pieces.append(states)
    count = sum(len(piece["world"]) for piece in pieces)
    manifest = {
        "parent_sha256": parent_hash,
        "training_tile": atlas.specs[0][0],
        "level": 0,
        "std": std,
        "rho": rho,
        "seeds": seeds,
        "attempts": worlds * len(seeds),
        "examined_load_events": len(records),
        "states": count,
        "qualified_events": sum(r["qualified"] for r in records),
        "minimum_dx_m": 0.05,
        "minimum_whole_foot_clearance_m": 0.02,
        "prior_stance_steps": 2,
        "event_definition": "forward_footstep",
        "initial_sha256": initial,
    }
    if pieces:
        states = {k: torch.cat([part[k] for part in pieces]) for k in pieces[0]}
        manifest["left"] = int((states["foot"] == 0).sum())
        manifest["right"] = int((states["foot"] == 1).sum())
        torch.save({"manifest": manifest, "states": states}, folder / "bank.pt")
        manifest["bank_sha256"] = checkpoint_sha256(folder / "bank.pt")
    (folder / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (folder / "events.json.gz").write_bytes(
        gzip.compress((json.dumps(records, allow_nan=False) + "\n").encode(), mtime=0)
    )
    print(
        folder.name,
        count,
        "qualified states from",
        len(records),
        "load events",
        flush=True,
    )
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--worlds", type=int, default=256)
    args = p.parse_args()
    if args.worlds < 1:
        p.error("--worlds must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if not cp["config"].get("continuous_course") or not cp["run"]["from_scratch"]:
        p.error("Expected an independently initialized continuous-course policy")
    name, cfg = next(iter(stage_specs("D", "train", cp["run"]["train_rows"])))
    atlas = TerrainCourse(
        [(name, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    sha = checkpoint_sha256(args.checkpoint)
    screen = []
    for std, rho in ((0.4, 0.90), (0.8, 0.90), (1.6, 0.90), (0.8, 0.97), (1.6, 0.97)):
        folder = args.output / f"std_{std:.1f}_rho_{rho:.2f}"
        screen.append(
            collect_bank(
                cp, atlas, std, rho, [5101, 5102, 5103, 5104], args.worlds, folder, sha
            )
        )
    best = max(screen, key=lambda r: (r["states"], -r["std"], -r["rho"]))
    summary = {
        "parent_sha256": sha,
        "screen": screen,
        "selected": [best["std"], best["rho"]],
    }
    if best["states"]:
        folder = args.output / "replication"
        rep = collect_bank(
            cp,
            atlas,
            best["std"],
            best["rho"],
            [5201, 5202, 5203, 5204],
            args.worlds,
            folder,
            sha,
        )
        summary["replication"] = rep
        if rep["states"]:
            bank = torch.load(folder / "bank.pt", weights_only=True, map_location="cpu")
            with torch.no_grad():
                follow, initial = probe_recovery(cp, atlas, bank, 5301)
            summary["independent_recovery"] = {
                "initial_sha256": initial,
                "n": len(follow),
                "horizons": {
                    h: {
                        k: sum(r[h][k] for r in follow)
                        for k in (
                            "survived",
                            "alive_and_forward",
                            "alive_and_opposite_step",
                        )
                    }
                    for h in ("50", "100", "250")
                },
            }
            (folder / "recovery.json").write_text(
                json.dumps(follow, allow_nan=False) + "\n"
            )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
