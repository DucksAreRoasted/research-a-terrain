"""Compare the old and proposed short-map settings on identical physical walk traces."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.mapping.pstm_ablation import GRID, replay_depth
from experiments.mapping.pstm_baseline import aggregate, score
from research_a.robots.g1 import CONTROL_DECIMATION
from research_a.simulation.sensors import MujocoCamera, camera_rays
from research_a.terrains.geometry import KINDS
from research_a.terrains.library import config_from_id
from research_a.terrains.surface import Surface

CONFIGURATIONS = {
    "old": ("1.0", "baseline"),
    "proposed": ("1.5", "span_5cm_vertex_1.2cm"),
    "history_only": ("1.5", "baseline"),
    "guard_only": ("1.0", "span_5cm_vertex_1.2cm"),
}
REGIONS = ("all_points", "near_edges", "course_near_edges")


def measure(poses, capture, oracle, course_limits, rays):
    xy, truth, edge, estimates = replay_depth(
        poses,
        capture,
        oracle,
        grid=GRID[:7],
        configurations=CONFIGURATIONS.values(),
        rays=rays,
    )
    low, high = course_limits
    course = (xy[..., 0] >= low) & (xy[..., 0] <= high)
    regions = (np.ones_like(edge), edge, edge & course)
    metrics = {
        name: {
            key: score(estimate, truth, mask)
            for key, mask in zip(REGIONS, regions, strict=True)
        }
        for name, condition in CONFIGURATIONS.items()
        for estimate in (estimates[condition],)
    }
    known_old = np.isfinite(estimates[CONFIGURATIONS["old"]])
    known_new = np.isfinite(estimates[CONFIGURATIONS["proposed"]])
    solid = np.isfinite(truth)
    gained = ~known_old & known_new
    lost = known_old & ~known_new
    paired = {
        key: {
            "surface_gained": int((mask & solid & gained).sum()),
            "surface_lost": int((mask & solid & lost).sum()),
            "false_surface_added": int((mask & ~solid & gained).sum()),
            "false_surface_removed": int((mask & ~solid & lost).sum()),
        }
        for key, mask in zip(REGIONS, regions, strict=True)
    }
    return {"conditions": metrics, "paired": paired, "control_frames": len(poses)}


def recorded_walk(path, group, rays):
    with np.load(path) as log:
        tile = str(log["patch_id"])
        config = config_from_id(tile)
        surface = Surface(config)
        poses = log["truth_pose"][::CONTROL_DECIMATION]
        indices = log["camera_index"] // CONTROL_DECIMATION
        ranges = dict(zip(indices, log["ranges"], strict=True))
        metrics = measure(
            poses,
            lambda step, _, _rotation: ranges[step],
            surface.sample,
            (surface.start, surface.end),
            rays,
        )
        return {
            "tile": tile,
            "kind": config.kind,
            "group": group,
            "source": str(path),
            "terminal_status": str(log["status"]),
            "final_x_m": float(poses[-1, 0]),
            **metrics,
        }


def server_stairs(run, reference, rays):
    import mujoco
    import torch

    from research_a.online.env import flat_model
    from research_a.online.staircase import Staircase

    terrain = Staircase()
    camera = MujocoCamera(flat_model(terrain=terrain), rays)
    result = []
    for seed in sorted({r["seed"] for r in reference}):
        with np.load(run / f"after_training_{seed}.npz") as raw:
            active, qpos = raw["active"], raw["qpos"]
        for row in (r for r in reference if r["seed"] == seed):
            i = row["episode"]
            end = int(np.flatnonzero(active[:, i])[-1]) + 1
            trajectory = qpos[:end, i]

            def capture(step, _position, _rotation, trajectory=trajectory):
                camera.data.qpos[:] = trajectory[step]
                mujoco.mj_fwdPosition(camera.model, camera.data)
                return camera.capture_current()

            def oracle(xy):
                return terrain.height(torch.from_numpy(xy)).numpy()

            metrics = measure(
                trajectory[:, :7], capture, oracle, (0, terrain.finish + 0.60), rays
            )
            verify_baseline(metrics["conditions"]["old"], row)
            result.append(
                {
                    "tile": f"server_{seed}_{i}",
                    "kind": "stairs",
                    "group": "server",
                    "completed": row["completed"],
                    **metrics,
                }
            )
    return result


def verify_baseline(old, reference):
    for region in ("all_points", "near_edges"):
        for key in ("surface_points", "matched_points", "void_points", "false_surface"):
            np.testing.assert_equal(old[region][key], reference[region][key])


def summarize(walks):
    return {
        name: {
            key: aggregate([walk["conditions"][name] for walk in walks], key)
            for key in REGIONS
        }
        for name in CONFIGURATIONS
    }


def csv_output(path, records):
    rows = []
    for group, terrain, data in records:
        for config, regions in data.items():
            for region, values in regions.items():
                rows.append(
                    {
                        "group": group,
                        "terrain_or_tile": terrain,
                        "configuration": config,
                        "region": region,
                        **values,
                    }
                )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--walking", type=Path, required=True)
    parser.add_argument("--focus", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prescribed", type=Path, required=True)
    parser.add_argument("--server", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    prescribed = {
        r["tile"]: r for r in json.loads(args.prescribed.read_text())["tiles"]
    }
    archived = {r["tile"]: r for r in reference["physical_library_walks"]}
    rays = camera_rays()
    walks = []
    for group, directory in (("original_six", args.walking), ("focus", args.focus)):
        for path in sorted(directory.glob("g1_walk_*.npz")):
            walk = recorded_walk(path, group, rays)
            tile = walk["tile"]
            if group == "original_six":
                verify_baseline(walk["conditions"]["old"], archived[tile])
            paired = prescribed[tile]["metrics"]
            walk["prescribed_comparison"] = {
                name: paired[f"history_{history}/original/{guard}"]
                for name, (history, guard) in CONFIGURATIONS.items()
            }
            walks.append(walk)
            print(tile, group, walk["terminal_status"], flush=True)
    if {r["kind"] for r in walks if r["group"] == "original_six"} != set(KINDS):
        raise ValueError("Missing an original terrain family")
    groups = {
        "all_physical_walks": {
            kind: summarize([r for r in walks if r["kind"] == kind]) for kind in KINDS
        },
        "original_six": {
            r["kind"]: summarize([r]) for r in walks if r["group"] == "original_six"
        },
        "focus_tiles": {
            r["tile"]: summarize([r]) for r in walks if r["group"] == "focus"
        },
    }
    extra = (
        server_stairs(args.server, reference["physical_stair_replays"], rays)
        if args.server
        else []
    )
    if extra:
        groups["server_stair_replays"] = {"stairs": summarize(extra)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": {
            "configurations": CONFIGURATIONS,
            "layout": "original 35 points",
            "depth": "same stored or reconstructed 10 Hz frames",
            "pose": "synchronized MuJoCo truth pose",
            "walk_controller": "unchanged legacy walking policy and archived E6 staircase policy",
        },
        "aggregate": groups,
        "walks": walks,
        "archived_stairs": extra,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    csv_output(
        args.output.with_suffix(".csv"),
        (
            (g, terrain, data)
            for g, values in groups.items()
            for terrain, data in values.items()
        ),
    )


if __name__ == "__main__":
    main()
