"""Paired history, query-layout and sparse-support tests on the PSTM validation tiles."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from experiments.mapping.pstm_baseline import (
    CAMERA_STEPS,
    PROBES,
    aggregate,
    reference_path,
    score,
)
from research_a.perception.frames import heading
from research_a.perception.memory import window
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.robots.g1 import CONTROL_DT
from research_a.simulation.sensors import MOUNT, MujocoCamera, camera_rays
from research_a.terrains.generator import terrain_xml
from research_a.terrains.geometry import KINDS
from research_a.terrains.library import patch_config
from research_a.terrains.surface import Surface

HISTORY_STEPS = {"0.5": 24, "1.0": 49, "1.5": 74}
LAYOUTS = {"original": 0, "forward_20cm": 1, "forward_40cm": 2}
GUARDS = {
    "baseline": (0.105, 0.016),
    "span_7.5cm": (0.075, 0.016),
    "span_6cm": (0.060, 0.016),
    "span_5cm": (0.050, 0.016),
    "span_5cm_vertex_1.2cm": (0.050, 0.012),
    "span_5cm_vertex_1.0cm": (0.050, 0.010),
    "span_5cm_vertex_0.8cm": (0.050, 0.008),
}
GRID = window(np.arange(-30, 131, 20) / 100, np.arange(-40, 41, 20) / 100)
KEYS = ("all_points", "near_edges", "front_core", "rear_points")


def conditions():
    return [(history, guard) for history in HISTORY_STEPS for guard in GUARDS]


def replay_depth(poses, capture, oracle, *, grid, configurations, rays):
    """Evaluate each configuration on one causal depth stream and one set of queries."""
    axes = [heading(p) for p in poses]
    xy = np.stack(
        [grid @ basis + p[:2] for p, (_, basis) in zip(poses, axes, strict=True)]
    )
    truth = oracle(xy)
    probes = oracle(xy[..., None, :] + PROBES)
    edge = (np.isfinite(probes) != np.isfinite(truth[..., None])).any(-1)
    edge |= (abs(probes - truth[..., None]) > 0.03).any(-1)
    max_history = max(HISTORY_STEPS[history] for history, _ in configurations)
    mapper = ShortTerrainMap(max_history, register_vertical=False)
    estimates = {
        cond: np.empty_like(truth, dtype=np.float32) for cond in configurations
    }
    for step, (p, (rotation, basis)) in enumerate(zip(poses, axes, strict=True)):
        t = step * CONTROL_DT
        if step % CAMERA_STEPS == 0:
            depth = capture(step, p[:3], rotation)
            local = organized_points(rays, depth, MOUNT)
            mapper.ingest(local, p[:3], rotation, basis, t, step)
        for (history, guard), heights in estimates.items():
            span, radius = GUARDS[guard]
            max_age = HISTORY_STEPS[history]
            z, age = mapper.query_height(
                xy[step],
                at=(t, step),
                max_age_steps=max_age,
                max_triangle_span_m=span,
                vertex_radius_m=radius,
            )
            heights[step] = z
            valid = np.isfinite(z)
            if valid.any() and (
                age[valid].min() < -1e-8
                or age[valid].max() > max_age * CONTROL_DT + 1e-8
            ):
                raise AssertionError(
                    "Sample used an observation outside the causal history"
                )
    return xy, truth, edge, estimates


def replay_tile(row_col):
    row, col = row_col
    cfg = patch_config("validation", row, col)
    surface = Surface(cfg)
    poses = reference_path(surface)
    rays = camera_rays()
    camera = MujocoCamera(terrain_xml(cfg), rays)
    mujoco.mj_forward(camera.model, camera.data)
    _, truth, edge, estimates = replay_depth(
        poses,
        lambda _, position, rotation: camera.capture_at(position, rotation),
        surface.sample,
        grid=GRID,
        configurations=conditions(),
        rays=rays,
    )

    metrics = {}
    for (history, guard), estimate in estimates.items():
        for layout, start in LAYOUTS.items():
            # The seven rows are a subset of one query array, so overlapping physical
            # locations are paired exactly across layouts.
            cols = slice(start, start + 7)
            selected = truth[:, cols]
            known = estimate[:, cols]
            prefix = f"history_{history}/{layout}/{guard}"
            metrics[prefix] = {
                "all_points": score(
                    known, selected, np.ones(selected.shape, dtype=bool)
                ),
                "near_edges": score(known, selected, edge[:, cols]),
                "front_core": score(
                    estimate[:, 2:7],
                    truth[:, 2:7],
                    np.ones(truth[:, 2:7].shape, dtype=bool),
                ),
                "rear_points": score(
                    known,
                    selected,
                    np.broadcast_to(GRID[cols, :, 0] < 0, selected.shape),
                ),
            }
    return {
        "tile": f"validation_r{row:02d}_c{col:02d}",
        "kind": cfg.kind,
        "difficulty": cfg.difficulty,
        "frames": len(poses),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--rows", type=int, nargs="+", default=range(10))
    args = parser.parse_args()
    reference = json.loads(args.baseline.read_text())
    original = {row["tile"]: row for row in reference["tiles"]}
    indices = [(row, col) for row in args.rows for col in range(len(KINDS))]
    tiles = []
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=mp.get_context("spawn")
    ) as pool:
        for tile in pool.map(replay_tile, indices):
            ref = original[tile["tile"]]
            repeat = tile["metrics"]["history_1.0/original/baseline"]
            for region in ("all_points", "near_edges", "rear_points"):
                for key in (
                    "surface_points",
                    "matched_points",
                    "void_points",
                    "false_surface",
                ):
                    if ref[region][key] != repeat[region][key]:
                        raise AssertionError(
                            f"{tile['tile']} baseline mismatch for {region}.{key}"
                        )
            tiles.append(tile)
            print(tile["tile"], tile["kind"], flush=True)
    by_kind = {}
    for kind in KINDS:
        selected = [tile["metrics"] for tile in tiles if tile["kind"] == kind]
        by_kind[kind] = {
            condition: {
                key: aggregate([tile[condition] for tile in selected], key)
                for key in KEYS
            }
            for condition in selected[0]
        }
    output = {
        "protocol": {
            "history_s": list(HISTORY_STEPS),
            "forward_layout_offsets_cm": {
                name: 20 * idx for name, idx in LAYOUTS.items()
            },
            "sparse_support_limits_m": GUARDS,
            "sensor": "identical depth frames per tile for all conditions",
            "registry": "same validation tile IDs as the verified PSTM baseline",
        },
        "by_kind": by_kind,
        "tiles": tiles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
