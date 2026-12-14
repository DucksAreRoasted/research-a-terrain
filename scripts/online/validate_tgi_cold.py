"""Verify a frozen G1 checkpoint on fresh layouts at the five D difficulties."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from audit_tgi_repeat import compare_arms
from evaluate_pstm_holdout import evaluate
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import expand_specs
from research_a.online.terrain_course import course_specs, stage_specs
from research_a.online.transfer_holdout import geometry_id

ARMS = ("observed", "flattened", "filled", "centers_only", "constant", "nominal")


def layouts(block=0, *, box_layout="v1"):
    if block < 0:
        raise ValueError("Negative layout block")
    specs = list(stage_specs("D", "validation", [1, 3, 5, 7, 9], box_layout=box_layout))
    known = {
        geometry_id(cfg)
        for split, n, variants in (("train", 12, 2), ("validation", 10, 1))
        for _, cfg in course_specs(split, range(n), variants)
    }
    if box_layout == "v2":
        known.update(geometry_id(c) for _, c in stage_specs("D", "validation", range(10), box_layout="v2"))
    for center_first in ((False, True) if box_layout == "v2" else (False,)):
        train = stage_specs("D", "train", [11], box_layout=box_layout)
        known.update(geometry_id(c) for _, c in expand_specs(train, center_first=center_first))
    for b in range(block + 1):
        prefix = f"cold_b{b}_" if b else "cold_"
        fresh = [
            (prefix + name, replace(cfg, seed=26121300 + b * 100 + i))
            for i, (name, cfg) in enumerate(specs)
        ]
        hashes = {geometry_id(cfg) for _, cfg in fresh}
        if hashes & known or len(hashes) != 30:
            raise ValueError("Duplicate development layout")
        known.update(hashes)
    return fresh


def remove_height_features(scan, arm, reference):
    """For H only. Preserve both query centers. Unknown positions use sentinel 2."""
    if scan.ndim != 2 or scan.shape[1] != 102:
        raise ValueError("Expected two H windows")
    result = scan.clone().reshape(-1, 2, 51)
    h = result[..., 2:]
    if arm == "filled":
        valid = h != 2
        count = valid.sum(-1, keepdim=True)
        avg = (valid * h).sum(-1, keepdim=True) / count.clamp_min(1)
        h.copy_(torch.where(count > 0, avg, reference))
    elif arm in ("centers_only", "constant"):
        h.fill_(reference)
    else:
        raise ValueError(arm)
    return result.flatten(1)


class StartAudit:
    def start(self, _, env, geo):
        if env.cold is not None or env.curriculum is not None:
            raise ValueError("Training perturbations are disabled for validation")
        state = torch.cat((env.qpos, env.qvel, env.ctrl), -1)
        self.fingerprint = hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()

    def before_step(self, *args):
        pass

    def after_step(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--noise-pair",
        action="store_true",
        help="Include noisy measurements with paired initial states",
    )
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="Add four diagnostic arms")
    parser.add_argument(
        "--reference", type=float, default=0.3, help="Constant normalized height"
    )
    args = parser.parse_args()
    cp = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if not cp["config"].get("tgi_cold") or cp["ppo_optimizer"] is not None:
        parser.error("Use a pure TGI cold checkpoint")
    if args.full and (
        cp["config"].get("representation", "H") != "H"
        or not -1 <= args.reference <= 1
        or cp["fpm"] is None
        or not cp.get("fpm_active", cp["fpm_round"] > cp["run"]["fpm_bootstrap"])
    ):
        parser.error(
            "Full diagnostics require active FPM, H windows and an in-range reference"
        )
    specs = layouts(args.block, box_layout=cp["config"].get("box_layout", "v1"))
    arms = ARMS if args.full else ARMS[:2]
    if args.noise_pair:
        arms += ("noisy",)
    manifest = {
        "tiles": [
            {"tile": k, "config": asdict(c), "geometry": geometry_id(c)}
            for k, c in specs
        ],
        "seed": 12617,
        "actor_key": "ema",
        "steps": 1050,
        "repeats": 4,
        "block": args.block,
        "round": cp["round"],
        "sha256": checkpoint_sha256(args.checkpoint),
        "arms": arms,
        "reference": args.reference,
    }
    args.folder.mkdir(exist_ok=False, parents=True)
    (args.folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    data = {}
    initial = None
    for name in arms:
        torch.manual_seed(manifest["seed"])
        audit = StartAudit()
        nominal = name in ("nominal", "constant")
        transform = None
        if name in ("filled", "centers_only", "constant"):

            def transform(scan, arm=name):
                return remove_height_features(scan, arm, args.reference)

        noise_seed = 92617 + args.block if name == "noisy" else None
        rows = evaluate(
            cp,
            [],
            manifest["repeats"],
            manifest["seed"],
            manifest["steps"],
            specs=specs,
            stage="D",
            actor_key="ema",
            audit=audit,
            flatten_heights=name == "flattened",
            nominal=nominal,
            scan_transform=transform,
            sensor_noise_seed=noise_seed,
            trajectory=args.folder / (name + ".12617.npz"),
        )
        if initial is not None and initial != audit.fingerprint:
            raise ValueError("Mismatched initial conditions")
        initial = audit.fingerprint
        result = {
            "config": cp["config"],
            "actor_key": "ema",
            "round": cp["round"],
            "rows": rows,
            "initial_sha256": initial,
            "flatten_heights": name == "flattened",
            "nominal": nominal,
            "arm": name,
            "sensor_noise_seed": noise_seed,
            "sha256": manifest["sha256"],
        }
        data[name] = result
        (args.folder / (name + ".json")).write_text(
            json.dumps(result, allow_nan=False, indent=2)
        )
        print(name, initial, sum(row["passed"] for row in rows), len(rows), flush=True)
    (args.folder / "pairs.json").write_text(
        json.dumps(compare_arms(manifest, data), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
