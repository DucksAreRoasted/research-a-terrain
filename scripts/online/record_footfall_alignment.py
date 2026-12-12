"""Record the actor's pre-action scan and the same transition's physical landing."""

import argparse
import json
from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np
import torch
from evaluate_pstm_holdout import evaluate
from summarize_transfer import checkpoint_sha256

from research_a.models.rollout import heading
from research_a.robots.g1 import CONTROL_DT


class FootfallRecorder:
    def __init__(self):
        self.frames = defaultdict(list)
        self.hiking = None

    def __call__(self, env, state, details, following, contact, terms):
        reward = env.feedback_reward
        if self.hiking is None:
            if reward.rims is not None:
                raise ValueError(
                    "The FastD baseline requires the original support reward"
                )
            self.hiking = copy(reward)
            self.hiking.enable_hiking(env.model, env.atlas)

        # Reconstruct FastD's support term per foot and check against the
        # evaluator on every transition, including no-contact frames.
        feet, orient = reward.geo.feet(following)
        xy = feet[..., None, :2] + reward.grid @ heading(orient)[..., :2, :2].mT
        h, nearest, support, edge = reward.sample(xy)
        center = reward.grid.shape[0] // 2
        rel = (nearest - nearest[..., center : center + 1]).clamp(-1, 1)
        missing = ((rel.abs() - 0.03) / 0.01).sigmoid().mean(-1) + 1 - support.mean(-1)
        motion = reward.foot_motion(following)
        gap = motion[-1] - h
        flat = (gap - gap.mean(-1, keepdim=True)).clamp(-0.05, 0.05).square().mean(-1)
        legacy = (
            CONTROL_DT
            * contact[..., None]
            * torch.stack((3 * missing, 0.5 * edge.mean(-1), 300 * flat), -1)
        )
        torch.testing.assert_close(
            legacy.sum((1, 2)), -terms["support"], atol=2e-6, rtol=1e-5
        )

        foot, rotation, velocity, angular, _ = motion
        offset = self.hiking.volume @ rotation.mT
        point_speed = (
            velocity.unsqueeze(-2) + torch.linalg.cross(angular.unsqueeze(-2), offset)
        ).norm(dim=-1)
        depth = self.hiking.rims.depth(foot.unsqueeze(-2) + offset)
        hiking = (
            CONTROL_DT
            * self.hiking.edge_weight
            * (depth * (point_speed + 1e-3)).sum(-1)
        )
        if not self.frames:
            torch.testing.assert_close(
                hiking.sum(-1), -self.hiking.hiking_reward(motion)
            )

        root, rot = state[:2]
        predicted = root[:, None] + details["centers"] @ rot[:, :, :2].mT
        for name, tensor in {
            "centers": (predicted - env.origins[:, None])[..., :2],
            "query_xy": (details["xy"] - env.origins[:, None, :2]).reshape(
                -1, 2, 49, 2
            ),
            "heights": details["z"].reshape(-1, 2, 49),
            "landed": (feet - env.origins[:, None])[..., :2],
            "contact": contact,
            "legacy": legacy,
            "hiking": hiking,
        }.items():
            self.frames[name].append(tensor.cpu().numpy())

    def save(self, path):
        np.savez_compressed(path, **{k: np.stack(v) for k, v in self.frames.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1209, 1210])
    parser.add_argument("--steps", type=int, default=1050)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cp = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if cp["fpm_round"] <= cp["run"]["fpm_bootstrap"]:
        raise ValueError("Expected an active online FPM")
    cp["record_regional_loads"] = True
    meta = {
        "sha256": checkpoint_sha256(args.checkpoint),
        "config": cp["config"],
        "stage": "D",
        "actor_key": "ema",
        "blind_set": False,
        "steps": args.steps,
        "rows": [],
    }
    for seed in args.seeds:
        torch.manual_seed(seed)
        recorder = FootfallRecorder()
        rows = evaluate(
            cp,
            [1, 3, 5, 7, 9],
            2,
            seed,
            args.steps,
            stage="D",
            trajectory=args.output / f"FastD.{seed}.npz",
            record_transition=recorder,
        )
        recorder.save(args.output / f"scan.{seed}.npz")
        meta["rows"].extend(rows)
        (args.output / "FastD.json").write_text(
            json.dumps(meta, allow_nan=False) + "\n"
        )
        print(seed, len(rows), sum(row["passed"] for row in rows), flush=True)


if __name__ == "__main__":
    main()
