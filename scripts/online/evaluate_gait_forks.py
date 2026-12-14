"""Paired physical evaluation of forks from one from-scratch policy checkpoint."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from audit_replay_gait import touchdowns
from evaluate_pstm_holdout import evaluate
from probe_flat_exploration import physical, setup
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.recovery_starts import RecoveryStarts, is_forward_step
from research_a.online.terrain_course import TerrainCourse, stage_specs


@torch.no_grad()
def probe_recovery(cp, atlas, bank, seed, *, reference=None, use_ema=False):
    states = bank["states"]
    n = len(states["world"])
    torch.manual_seed(seed)
    reference = cp if reference is None else reference
    collector, _, _ = setup(cp, reference, atlas, seed, n, use_ema, amplitude=0.08)
    digest = place_recovery(collector, bank, seed)
    collector.collect(250, update_norm=False)
    return recovery_rows(collector, bank), digest


def place_recovery(collector, bank, seed):
    env = collector.env
    index = torch.arange(env.num_envs, device=env.device)
    # Fresh camera history at both natural and transplanted episode starts.
    starts = RecoveryStarts(bank, env, seed)
    starts.place(env, index, index)
    collector.active.copy_(starts.contacts)
    return hashlib.sha256(
        torch.cat((env.state(), env.ctrl, collector.active.float()), -1)
        .cpu()
        .numpy()
        .tobytes()
    ).hexdigest()


def recovery_rows(collector, bank):
    states = bank["states"]
    env = collector.env
    n = env.num_envs
    index = torch.arange(n, device=env.device)
    d = collector.replay.data
    first = d["episode"] == d["episode"][:1]
    hits = touchdowns(
        {
            **{k: d[k] for k in ("step", "episode", "fallen", "timeout")},
            "fz": d["foot_force"][..., 2],
        }
    )
    opposite = (hits & ~hits.all(-1, keepdim=True))[
        :, index, 1 - states["foot"].to(env.device)
    ]
    elapsed = first.sum(0)
    rows = [
        {
            "duration_s": 0.02 * int(elapsed[i]),
            "end_dx_m": float(
                d["next_state"][elapsed[i] - 1, i, 0] - d["state"][0, i, 0]
            ),
            "source_seed": int(states["seed"][i]),
            "source_world": int(states["world"][i]),
            "onset_step": int(states["step"][i]),
            "foot": int(states["foot"][i]),
        }
        for i in range(n)
    ]
    verified = bank["manifest"].get("event_definition") == "forward_footstep"
    if verified:
        from audit_recovery_steps import inspect_rows

        tick, world = (opposite & first & ~(d["fallen"] | d["timeout"])).nonzero(
            as_tuple=True
        )
        for row in rows:
            row["verified_opposite_tick"] = None
        for event in inspect_rows(
            collector, hits, [{"step": tick + 1, "world": world}]
        ):
            row = rows[event["world"]]
            if row["verified_opposite_tick"] is None and is_forward_step(event):
                row["verified_opposite_tick"] = event["step"]
    for end in (50, 100, 250):
        live = first[end - 1] & ~(d["fallen"] | d["timeout"])[end - 1]
        dx = d["next_state"][end - 1, :, 0] - d["state"][0, :, 0]
        opposite_step = (opposite[:end] & first[:end]).any(0)
        for i, row in enumerate(rows):
            row[str(end)] = {
                "survived": bool(live[i]),
                "dx_m": float(dx[i]) if live[i] else None,
                "alive_and_forward": bool(live[i] & (dx[i] >= 0.30 * end * 0.02)),
                "alive_and_opposite_step": bool(live[i] & opposite_step[i]),
            }
            if verified:
                landed = row["verified_opposite_tick"]
                row[str(end)]["walk_with_verified_step"] = (
                    row[str(end)]["alive_and_forward"]
                    and landed is not None
                    and landed <= end
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("branches", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--flat-seeds", nargs="+", type=int, default=[2409, 2410])
    p.add_argument(
        "--recovery-probes",
        type=Path,
        help="Compare reset curricula and test disjoint physical transfer states",
    )
    args = p.parse_args()
    probes = (
        torch.load(args.recovery_probes, weights_only=True, map_location="cpu")
        if args.recovery_probes
        else None
    )
    args.output.mkdir(exist_ok=False, parents=True)
    parent_hash = checkpoint_sha256(args.parent)
    summary = {}
    starts = {}
    configs = []
    intervention = (
        {"recovery_starts", "recovery_bank_sha256"} if probes else {"imag_noise"}
    )
    if probes and probes["manifest"]["parent_sha256"] != parent_hash:
        raise ValueError("Hold-out starts must come from the same pre-update policy")
    probe_sha = checkpoint_sha256(args.recovery_probes) if probes else None
    for j, path in enumerate([args.parent, *args.branches]):
        cp = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        name = path.parent.name
        if name in summary or (j and cp["run"]["checkpoint_sha256"] != parent_hash):
            raise ValueError("Expected distinctly named forks of the same saved state")
        if j:
            configs.append(
                {
                    k: v
                    for k, v in cp["run"].items()
                    if k != "output" and k not in intervention
                }
            )
        kind, cfg = next(iter(stage_specs("D", "validation", [1])))
        atlas = TerrainCourse(
            [(kind, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
        )
        flat = []
        for seed in args.flat_seeds:
            torch.manual_seed(seed)
            # The training flat gate observes the active Actor under collection noise.
            rows, _, _, _, digest, amp = physical(cp, cp, atlas, seed, 256, False)
            if starts.setdefault(seed, digest) != digest:
                raise ValueError("Flat reset mismatch between policies")
            flat.extend(dict(seed=seed, world=i, **row) for i, row in enumerate(rows))
        terrain = []
        for seed in (1209, 1210):
            torch.manual_seed(seed)
            terrain.extend(evaluate(cp, [1, 3, 5, 7, 9], 2, seed, 1050, stage="D"))
        out = {"flat": flat, "terrain": terrain}
        if probes:
            enrolled = cp["restart"].get("recovery_starts")
            if enrolled and set(enrolled["bank"]["manifest"]["initial_sha256"]) & set(
                probes["manifest"]["initial_sha256"]
            ):
                raise ValueError("Recovery probe and training seeds overlap")
            rows, digest = probe_recovery(cp, atlas, probes, 4201)
            if starts.setdefault("recovery", digest) != digest:
                raise ValueError("Recovery initial states differ")
            out["recovery"] = rows
        (args.output / (name + ".json.gz")).write_bytes(
            gzip.compress((json.dumps(out, allow_nan=False) + "\n").encode(), mtime=0)
        )
        trainlog = [
            json.loads(line)
            for line in (path.parent / "metrics.jsonl").read_text().splitlines()
        ]
        metrics = next(r for r in trainlog if r["round"] == cp["round"])
        summary[name] = {
            "checkpoint_sha256": checkpoint_sha256(path),
            "round": cp["round"],
            "imagination_std": cp["config"]["imag_noise"],
            "physical_std": amp,
            "physical_transitions": metrics["transitions"],
            "wm_updates": cp["restart"]["wm_updates"],
            "actor_updates": cp["restart"]["actor_updates"],
            "curriculum_levels": metrics["course_levels"],
            "training_flat_window": metrics["gait_window"],
            "flat": {
                "episodes": len(flat),
                "survived": sum(r["survived"] for r in flat),
                "both_feet": sum(
                    min(r["left_onsets"], r["right_onsets"]) > 0 for r in flat
                ),
                "passed_all_three": sum(r["passed_all_three"] for r in flat),
                "mean_dx_m": mean(r["distance_m"] for r in flat),
                "mean_speed_mae": mean(r["speed_mae"] for r in flat),
            },
            "terrain": {
                "episodes": len(terrain),
                "passed": int(sum(r["passed"] for r in terrain)),
                "fell": int(sum(r["fell"] for r in terrain)),
                "mean_farthest_x_m": mean(r["farthest_m"] for r in terrain),
                "mean_alive_seconds": 0.02 * mean(r["steps"] for r in terrain),
            },
        }
        if probes:
            summary[name]["recovery_resets"] = metrics.get("recovery_resets", 0)
            summary[name]["heldout_recovery"] = {
                "n": len(out["recovery"]),
                "mean_duration_s": mean(r["duration_s"] for r in out["recovery"]),
                "mean_dx_m": mean(r["end_dx_m"] for r in out["recovery"]),
                "horizons": {
                    end: {
                        k: sum(r[end][k] for r in out["recovery"])
                        for k in (
                            "survived",
                            "alive_and_forward",
                            "alive_and_opposite_step",
                            *(
                                ("walk_with_verified_step",)
                                if "verified_opposite_tick" in out["recovery"][0]
                                else ()
                            ),
                        )
                    }
                    for end in ("50", "100", "250")
                },
            }
        print(name, summary[name], flush=True)
    if any(cfg != configs[0] for cfg in configs[1:]):
        raise ValueError("Fork configurations differ beyond the requested intervention")
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "parent_sha256": parent_hash,
                **({"recovery_probe_sha256": probe_sha} if probes else {}),
                "initial_sha256": starts,
                "results": summary,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
