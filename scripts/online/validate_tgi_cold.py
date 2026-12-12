"""Verify a frozen G1 checkpoint on fresh layouts at the five D difficulties."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import torch
from evaluate_pstm_holdout import evaluate
from summarize_transfer import checkpoint_sha256

from research_a.online.terrain_course import course_specs, stage_specs
from research_a.online.transfer_holdout import geometry_id


def layouts():
    specs = list(stage_specs("D", "validation", [1, 3, 5, 7, 9]))
    fresh = [
        ("cold_" + name, replace(cfg, seed=26121300 + i))
        for i, (name, cfg) in enumerate(specs)
    ]
    known = {
        geometry_id(cfg)
        for split, n, variants in (("train", 12, 2), ("validation", 10, 1))
        for _, cfg in course_specs(split, range(n), variants)
    }
    hashes = {geometry_id(cfg) for _, cfg in fresh}
    if hashes & known or len(hashes) != 30:
        raise ValueError("Duplicate development layout")
    return fresh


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
    args = parser.parse_args()
    cp = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if not cp["config"].get("tgi_cold") or cp["ppo_optimizer"] is not None:
        parser.error("Use a pure TGI cold checkpoint")
    specs = layouts()
    manifest = dict(
        tiles=[dict(tile=k, config=asdict(c), geometry=geometry_id(c)) for k, c in specs],
        seed=12617, actor_key="ema", steps=1050, repeats=4,
        round=cp["round"], sha256=checkpoint_sha256(args.checkpoint),
    )
    args.folder.mkdir(exist_ok=False, parents=True)
    (args.folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    initial = None
    for name in ("observed", "flattened"):
        torch.manual_seed(manifest["seed"])
        audit = StartAudit()
        rows = evaluate(
            cp, [], manifest["repeats"], manifest["seed"], manifest["steps"],
            specs=specs, stage="D", actor_key="ema", audit=audit,
            flatten_heights=name == "flattened",
            trajectory=args.folder / (name + ".12617.npz"),
        )
        if initial is not None and initial != audit.fingerprint:
            raise ValueError("Mismatched initial conditions")
        initial = audit.fingerprint
        result = dict(
            config=cp["config"], actor_key="ema", round=cp["round"], rows=rows,
            initial_sha256=initial, flatten_heights=name == "flattened",
        )
        (args.folder / (name + ".json")).write_text(
            json.dumps(result, allow_nan=False, indent=2)
        )
        print(name, initial, sum(row["passed"] for row in rows), len(rows), flush=True)


if __name__ == "__main__":
    main()
