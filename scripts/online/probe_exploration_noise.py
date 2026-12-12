"""Flat physics only. Factor exploration amplitude and time correlation at fixed policy weights."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
from probe_flat_exploration import physical

from research_a.online.continuous_course import scaled_spec
from research_a.online.terrain_course import TerrainCourse, stage_specs


class CorrelatedNoise:
    def __init__(self, rho):
        if not 0 <= rho < 1:
            raise ValueError("Correlation must be in [0, 1)")
        self.rho = rho
        self.innovation = math.sqrt(1 - rho * rho)
        self.last = None

    def __call__(self, eps, steps):
        if self.last is not None:
            eps = torch.where(
                (steps == 0)[:, None], eps, self.rho * self.last + self.innovation * eps
            )
        self.last = eps
        return eps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads((args.baseline / "summary.json").read_text())
    ref = torch.load(
        args.checkpoints / "models_3000.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    key, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=ref["config"]["pit_floor"]
    )
    summary = {}
    for k in (500, 3000):
        name = "B" + str(k)
        cp = torch.load(
            args.checkpoints / f"models_{k}.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        existing = json.loads((args.baseline / (name + ".json")).read_text())
        worlds = base["physical"][name]["episodes"] // len(base["seeds"])
        for scale, rho in ((0.08, 0.0), (0.08, 0.90), (0.40, 0.0), (0.40, 0.90)):
            tag = f"{name}-std{scale:.2f}-rho{rho:.2f}"
            if scale == 0.08 and rho == 0.0:
                rows = existing
            else:
                rows = []
                for seed in base["seeds"]:
                    torch.manual_seed(seed)
                    part, _, _, _, digest, _ = physical(
                        cp,
                        ref,
                        atlas,
                        seed,
                        worlds,
                        False,
                        amplitude=scale,
                        filter_noise=CorrelatedNoise(rho) if rho else None,
                    )
                    if digest != base["initial_sha256"][str(seed)]:
                        raise ValueError("Initial conditions differ from the baseline")
                    for i, row in enumerate(part):
                        row.update(seed=seed, world=i)
                    rows.extend(part)
                (args.output / (tag + ".json")).write_text(
                    json.dumps(rows, allow_nan=False) + "\n"
                )
            stats = {
                "episodes": len(rows),
                "survived": sum(r["survived"] for r in rows),
                "at_least_one_onset": sum(
                    r["left_onsets"] + r["right_onsets"] > 0 for r in rows
                ),
                "both_feet": sum(
                    min(r["left_onsets"], r["right_onsets"]) > 0 for r in rows
                ),
                "passed_all_three": sum(r["passed_all_three"] for r in rows),
                "mean_displacement_m": mean(r["distance_m"] for r in rows),
                "mean_speed_mae": mean(r["speed_mae"] for r in rows),
            }
            if all("one_second_after_onset" in r for r in rows):
                stats.update(
                    one_second_after_onset=sum(
                        r["one_second_after_onset"] for r in rows
                    ),
                    forward_after_onset=sum(r["forward_after_onset"] for r in rows),
                )
            summary[tag] = stats
            print(tag, stats, flush=True)
            (args.output / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
