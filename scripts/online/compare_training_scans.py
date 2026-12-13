"""Cross training and evaluation height sources on paired physical starts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from evaluate_pstm_holdout import evaluate
from probe_flat_exploration import physical
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.terrain_course import TerrainCourse, stage_specs
from research_a.robots.g1 import CONTROL_DT


class InitialScan:
    """Record the input seen by each EMA at the first decision on full terrain."""

    def start(self, cp, env, geo):
        state = torch.cat((env.state(), env.ctrl), -1)
        self.initial = hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()

    def before_step(
        self, tick, env, actor, history, mask, cmd, scan, flattened, action, raw, live
    ):
        if tick:
            return
        heights = scan.unflatten(-1, (2, 51))[..., 2:]
        scaled = actor.extra_norm(scan).unflatten(-1, (2, 51))[..., 2:]
        target = env.joints.targets(action)
        self.values = {
            "height_input_abs_z_mean": scaled.abs().mean((1, 2)).tolist(),
            "unknown_fraction": (heights == 2).float().mean((1, 2)).tolist(),
            "joint_target_rad": target.tolist(),
        }

    def after_step(self, tick, feet, bearing):
        pass


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def matched_settings(paths, expected_round):
    configs = []
    checkpoints = []
    for source, path in zip(("pstm", "truth"), paths, strict=True):
        cp = load(path)
        if (
            cp["round"] != expected_round
            or cp["config"]["scan_source"] != source
            or not cp["config"]["continuous_course"]
        ):
            raise ValueError(
                "Expected matching continuous-course rounds and scan sources"
            )
        configs.append(
            {
                k: v
                for k, v in cp["run"].items()
                if k not in {"checkpoint", "checkpoint_sha256", "output", "scan_source"}
            }
        )
        checkpoints.append(cp)
    if configs[0] != configs[1]:
        raise ValueError(
            "Training settings differ outside the observation intervention"
        )
    return checkpoints


def run(cp, source, paired):
    spec = next(iter(stage_specs("D", "validation", [1])))
    flat_atlas = TerrainCourse(
        [(spec[0], scaled_spec(spec[1], 0))], pit_floor=cp["config"]["pit_floor"]
    )
    use_truth = source == "truth"
    flat, terrain = [], []
    for seed in (2509, 2510):
        torch.manual_seed(seed)
        rows, _, _, _, digest, _ = physical(
            cp, cp, flat_atlas, seed, 256, False, truth=use_truth
        )
        if paired.setdefault(f"flat/{seed}", digest) != digest:
            raise ValueError("Flat initial states differ")
        flat.extend({"seed": seed, "world": i, **r} for i, r in enumerate(rows))
    for seed in (1209, 1210):
        torch.manual_seed(seed)
        audit = InitialScan()
        rows = evaluate(
            cp, [1, 3, 5, 7, 9], 2, seed, 1050, stage="D", truth=use_truth, audit=audit
        )
        if paired.setdefault(f"D/{seed}", audit.initial) != audit.initial:
            raise ValueError("Full-terrain initial states differ")
        for i, row in enumerate(rows):
            row["first_scan"] = {k: v[i] for k, v in audit.values.items()}
        terrain.extend(rows)
    return {"flat": flat, "D": terrain}


def summarize(data):
    flat, terrain = data["flat"], data["D"]
    return {
        "flat_episodes": len(flat),
        "flat_passed": sum(r["passed_all_three"] for r in flat),
        "flat_survived": sum(r["survived"] for r in flat),
        "flat_both_feet": sum(
            min(r["left_onsets"], r["right_onsets"]) > 0 for r in flat
        ),
        "flat_mean_dx_m": mean(r["distance_m"] for r in flat),
        "flat_mean_speed_mae_mps": mean(r["speed_mae"] for r in flat),
        "D_episodes": len(terrain),
        "D_passed": int(sum(r["passed"] for r in terrain)),
        "D_fell": int(sum(r["fell"] for r in terrain)),
        "D_mean_survival_s": CONTROL_DT * mean(r["steps"] for r in terrain),
        "D_mean_farthest_x_m": mean(r["farthest_m"] for r in terrain),
        "D_first_abs_height_z": mean(
            r["first_scan"]["height_input_abs_z_mean"] for r in terrain
        ),
        "D_first_unknown_frac": mean(
            r["first_scan"]["unknown_fraction"] for r in terrain
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pstm", required=True, nargs=2, type=Path, metavar=("BEFORE_ACTOR", "AFTER")
    )
    p.add_argument(
        "--truth", required=True, nargs=2, type=Path, metavar=("BEFORE_ACTOR", "AFTER")
    )
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    warmup_paths, trained_paths = zip(args.pstm, args.truth, strict=True)
    warmup = matched_settings(warmup_paths, 300)
    trained = matched_settings(trained_paths, 500)
    for name, weight in warmup[0]["actor"].items():
        if name.startswith("net."):
            torch.testing.assert_close(weight, warmup[1]["actor"][name], rtol=0, atol=0)
    args.output.mkdir(parents=True, exist_ok=False)
    paired, results, receipts = {}, {}, {}
    for group, cp, warmup_cp, parent_path, trained_path in zip(
        ("pstm", "truth"), trained, warmup, warmup_paths, trained_paths, strict=True
    ):
        parent = checkpoint_sha256(parent_path)
        if (
            cp["run"]["checkpoint_sha256"] != parent
            or warmup_cp["restart"]["actor_updates"] != 0
        ):
            raise ValueError("Expected a full restart before the first policy update")
        receipts[group] = {
            "parent": parent,
            "trained": checkpoint_sha256(trained_path),
            "wm_updates": cp["restart"]["wm_updates"],
            "actor_updates": cp["restart"]["actor_updates"],
            "transitions": cp["restart"]["replay"]["count"] * cp["run"]["envs"],
        }
        summaries, targets = {}, {}
        for source in ("pstm", "truth"):
            data = run(cp, source, paired)
            out = args.output / f"{group}_on_{source}.json.gz"
            out.write_bytes(
                gzip.compress(
                    (json.dumps(data, allow_nan=False) + "\n").encode(), mtime=0
                )
            )
            summaries[source] = summarize(data)
            targets[source] = {
                (r["seed"], r["tile"], r["repeat"]): r["first_scan"]["joint_target_rad"]
                for r in data["D"]
            }
            print(group, source, summaries[source], flush=True)
        if targets["pstm"].keys() != targets["truth"].keys():
            raise ValueError("Full-terrain episode identities differ")
        summaries["first_joint_target_mae_rad_when_switching"] = mean(
            abs(x - y)
            for key, target in targets["pstm"].items()
            for x, y in zip(target, targets["truth"][key], strict=True)
        )
        results[group] = summaries
    for field in ("wm_updates", "actor_updates", "transitions"):
        if receipts["pstm"][field] != receipts["truth"][field]:
            raise ValueError(f"Training budgets differ for {field}")
    report = {
        "train_seed": trained[0]["run"]["seed"],
        "initial_actor_weights_equal": True,
        "receipts": receipts,
        "evaluation_initial_sha256": paired,
        "results": results,
    }
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
