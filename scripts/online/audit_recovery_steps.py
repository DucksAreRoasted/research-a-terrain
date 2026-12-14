"""Measure true sole advance and collision clearance during load-defined transfers on flat ground."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from audit_replay_gait import touchdowns
from collect_recovery_starts import capture
from probe_flat_exploration import setup
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.recovery_starts import describe_transfer, foot_trace
from research_a.online.terrain_course import TerrainCourse, stage_specs


def inspect_rows(collector, hits, samples):
    env = collector.env
    d = collector.replay.data
    result = []
    for sample in samples:
        for world, step in zip(
            sample["world"].tolist(), sample["step"].tolist(), strict=True
        ):
            side = int(torch.nonzero(hits[step - 1, world]).item())
            q = (
                torch.cat(
                    (d["state"][0:1, world, :36], d["next_state"][:step, world, :36])
                )
                .cpu()
                .numpy()
            )
            if not (d["episode"][:step, world] == d["episode"][0, world]).all():
                raise ValueError("Trajectory crosses reset")
            origin = np.asarray(env.atlas.origins[0])
            force = d["foot_force"][:step, world, :, 2].tolist()
            trace = foot_trace(env.model, q, side, origin)
            result.append(
                {
                    "world": world,
                    "step": step,
                    "foot": side,
                    **describe_transfer(force, trace, side),
                    "force_z_n": force,
                    "foot_xyz_clearance_inside": trace,
                }
            )
    return result


def grouped(rows):
    established = [r for r in rows if r["prior_stance"] and r["over_flat_tile"]]
    counts = {}
    for advance, clearance in ((0.02, 0.01), (0.05, 0.02), (0.10, 0.03)):
        counts[f"dx_{advance:.2f}_clearance_{clearance:.2f}"] = sum(
            r["dx_m"] >= advance and r["peak_clearance_m"] >= clearance
            for r in established
        )
    return {
        "events": len(rows),
        "established_on_flat": len(established),
        "no_prior_stance": sum(not r["prior_stance"] for r in rows),
        "partly_outside_flat": sum(not r["over_flat_tile"] for r in rows),
        "median_dx_m_established": median(r["dx_m"] for r in established)
        if established
        else None,
        "median_peak_clearance_m_established": median(
            r["peak_clearance_m"] for r in established
        )
        if established
        else None,
        "sensitivity_counts": counts,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("training_bank", type=Path)
    p.add_argument("probe_bank", type=Path)
    p.add_argument("walking_control", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True, mmap=True)
    key, cfg = next(iter(stage_specs("D", "train", parent["run"]["train_rows"])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=parent["config"]["pit_floor"]
    )
    all_rows = {}
    summary = {}
    for label, path in (("training", args.training_bank), ("probe", args.probe_bank)):
        old = torch.load(path, map_location="cpu", weights_only=True)
        states = old["states"]
        original = {
            (int(s), int(w)): i
            for i, (s, w) in enumerate(
                zip(states["seed"], states["world"], strict=True)
            )
        }
        seeds = list(map(int, old["manifest"]["initial_sha256"]))
        worlds = old["manifest"]["attempts"] // len(seeds)
        rows = []
        for seed in seeds:
            collector, hits, raw, initial = capture(parent, atlas, seed, worlds)
            current = inspect_rows(collector, hits, raw)
            del collector, hits
            if initial != old["manifest"]["initial_sha256"][seed]:
                raise ValueError("Acquisition reset states changed")
            for item, record in zip(
                current,
                [(r, i) for r in raw for i in range(len(r["step"]))],
                strict=True,
            ):
                r, i = record
                w = item["world"]
                assert w == int(r["world"][i])
                j = original.get((seed, w))
                same_event = j is not None and (item["step"], item["foot"]) == (
                    int(states["step"][j]),
                    int(states["foot"][j]),
                )
                item.update(seed=seed, same_event=same_event, bank_index=j)
                item["exact_snapshot"] = same_event and all(
                    torch.equal(r[k][i].cpu(), states[k][j])
                    for k in ("qpos_local", "qvel", "ctrl", "contact", "warmstart")
                )
            rows.extend(current)
        all_rows[label] = rows
        summary[label] = {
            "original_events": len(original),
            "matched_event": sum(r["same_event"] for r in rows),
            "exact_snapshot": sum(r["exact_snapshot"] for r in rows),
            **grouped(rows),
            "exact_only": grouped([r for r in rows if r["exact_snapshot"]]),
        }
        print(label, summary[label], flush=True)
    cp = torch.load(
        args.walking_control, map_location="cpu", weights_only=True, mmap=True
    )
    seed = 3110
    collector, _, _ = setup(cp, parent, atlas, seed, 64, True, amplitude=0.10)
    collector.collect(250, update_norm=False)
    d = collector.replay.data
    hits = touchdowns(
        {
            **{k: d[k] for k in ("episode", "step", "fallen", "timeout")},
            "fz": d["foot_force"][..., 2],
        }
    )
    candidate = (
        (hits.sum(-1) == 1)
        & ~(d["fallen"] | d["timeout"])
        & (d["episode"] == d["episode"][:1])
    )
    # Check the first complete event with a preceding measured stance in each control episode.
    samples = []
    for world in range(64):
        for tick in candidate[:, world].nonzero().flatten().tolist():
            sample = {"step": torch.tensor([tick + 1]), "world": torch.tensor([world])}
            r = inspect_rows(collector, hits, [sample])[0]
            if r["prior_stance"]:
                samples.append({**r, "seed": seed})
                break
    all_rows["walking_control"] = samples
    summary["walking_control"] = {"worlds": 64, **grouped(samples)}
    raw = (json.dumps(all_rows, allow_nan=False) + "\n").encode()
    (args.output / "traces.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "parent_sha256": checkpoint_sha256(args.parent),
                "bank_sha256": [
                    checkpoint_sha256(args.training_bank),
                    checkpoint_sha256(args.probe_bank),
                ],
                "walking_control_sha256": checkpoint_sha256(args.walking_control),
                "traces_sha256": hashlib.sha256(raw).hexdigest(),
                "results": summary,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
