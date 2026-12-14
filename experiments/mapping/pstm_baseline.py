"""Measure causal short-term depth queries on all six validation terrain families."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from research_a.perception.frames import heading
from research_a.perception.observations import PELVIS_GRID
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.robots.g1 import CONTROL_DECIMATION, CONTROL_DT
from research_a.simulation.sensors import CAMERA_HZ, MOUNT, MujocoCamera, camera_rays
from research_a.terrains.generator import terrain_xml
from research_a.terrains.geometry import KINDS
from research_a.terrains.library import config_from_id, patch_config
from research_a.terrains.surface import Surface

MAX_AGE_STEPS = round(1.0 / CONTROL_DT) - 1
CAMERA_STEPS = round(1.0 / (CAMERA_HZ * CONTROL_DT))
PROBES = np.array(((0.04, 0), (-0.04, 0), (0, 0.04), (0, -0.04)))


def reference_path(surface):
    """Cover a tile with a prescribed camera path, including above gaps."""
    x = np.arange(0, surface.end + 0.45, 0.85 * CONTROL_DT)
    y = 0.29 * np.sin(1.4 * x)
    ground = surface.sample(np.column_stack((x, y)))
    solid = np.isfinite(ground)
    height = np.interp(x, x[solid], ground[solid])
    height = np.convolve(
        np.pad(height, (8, 8), mode="edge"), np.ones(17) / 17, mode="valid"
    )
    yaw = np.arctan(0.29 * 1.4 * np.cos(1.4 * x))
    pitch = np.deg2rad(2) * np.sin(2 * np.pi * x / 0.8)
    rotations = Rotation.from_euler("ZY", np.column_stack((yaw, pitch)))
    return np.column_stack((x, y, 0.78 + height, rotations.as_quat(scalar_first=True)))


def replay(poses, rays, capture, oracle):
    frames = []
    estimate, ages = [], []
    axes = [heading(pose) for pose in poses]
    xy = np.stack(
        [
            PELVIS_GRID @ basis + pose[:2]
            for pose, (_, basis) in zip(poses, axes, strict=True)
        ]
    )
    truth = oracle(xy)
    probes = oracle(xy[..., None, :] + PROBES)
    edge = (np.isfinite(probes) != np.isfinite(truth[..., None])).any(-1)
    edge |= (abs(probes - truth[..., None]) > 0.03).any(-1)
    mapper = ShortTerrainMap(MAX_AGE_STEPS, register_vertical=False)
    checks = {0, 52, len(poses) // 2, len(poses) - 1}
    for step, (pose, (rotation, basis)) in enumerate(zip(poses, axes, strict=True)):
        t = step * CONTROL_DT
        if step % CAMERA_STEPS == 0:
            depth = capture(step, pose[:3], rotation)
            frame = (
                organized_points(rays, depth, MOUNT),
                pose[:3],
                rotation,
                basis,
                t,
                step,
            )
            mapper.ingest(*frame)
            frames.append(frame)
        layers = mapper.query_layers(xy[step], at=(t, step))
        estimate.append(layers.height)
        ages.append(layers.age_steps)
        if step in checks:
            rebuilt = ShortTerrainMap(MAX_AGE_STEPS, register_vertical=False)
            for frame in frames:
                if step - MAX_AGE_STEPS <= frame[-1] <= step:
                    rebuilt.ingest(*frame)
            restored = rebuilt.query_layers(xy[step], at=(t, step))
            np.testing.assert_array_equal(layers.valid, restored.valid)
            np.testing.assert_array_equal(layers.age_steps, restored.age_steps)
            for attr in ("height", "age_s", "uncertainty_m"):
                np.testing.assert_allclose(
                    getattr(layers, attr), getattr(restored, attr)
                )
    estimate, ages = np.stack(estimate), np.stack(ages)
    valid = np.isfinite(estimate)
    assert ((ages[valid] >= 0) & (ages[valid] <= MAX_AGE_STEPS)).all()
    assert (ages[~valid] == -1).all()
    front = np.broadcast_to(PELVIS_GRID[..., 0] >= 0.0, truth.shape)
    return {
        "all_points": score(estimate, truth, np.ones_like(front)),
        "front_points": score(estimate, truth, front),
        "rear_points": score(estimate, truth, ~front),
        "near_edges": score(estimate, truth, edge),
        "camera_frames": len(frames),
        "control_frames": len(poses),
        "rebuild_checks": sum(step < len(poses) for step in checks),
        "max_source_age_steps": int(ages.max()),
    }


def score(estimate, truth, region):
    solid = region & np.isfinite(truth)
    measured = np.isfinite(estimate)
    matched = solid & measured
    error = abs(estimate[matched] - truth[matched])
    void = region & ~np.isfinite(truth)
    return {
        "surface_points": int(solid.sum()),
        "matched_points": int(matched.sum()),
        "abs_error_sum_m": float(error.sum()),
        "over_5cm": int((error > 0.05).sum()),
        "void_points": int(void.sum()),
        "false_surface": int((measured & void).sum()),
    }


def evaluate_tile(index):
    row, col = index
    config = patch_config("validation", row, col)
    surface = Surface(config)
    rays = camera_rays()
    camera = MujocoCamera(terrain_xml(config), rays)
    mujoco.mj_forward(camera.model, camera.data)
    metrics = replay(
        reference_path(surface),
        rays,
        lambda _, p, r: camera.capture_at(p, r),
        surface.sample,
    )
    return {
        "tile": f"validation_r{row:02d}_c{col:02d}",
        "kind": config.kind,
        "difficulty": config.difficulty,
        **metrics,
    }


def evaluate_stairs_replay(run):
    import torch

    from research_a.online.env import flat_model
    from research_a.online.staircase import Staircase

    course = Staircase()
    rays = camera_rays()
    camera = MujocoCamera(flat_model(terrain=course), rays)
    terrain_scene = mujoco.MjSpec()
    terrain_scene.worldbody.add_geom(
        name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05]
    )
    course.add_to(terrain_scene)
    terrain_camera = MujocoCamera(terrain_scene.compile(), rays)
    mujoco.mj_forward(terrain_camera.model, terrain_camera.data)
    evaluation = json.loads((run / "evaluations.json").read_text())
    results = []
    for batch in (b for b in evaluation if b["stage"] == "after_training"):
        seed = batch["seed"]
        with np.load(run / f"after_training_{seed}.npz") as data:
            active, qpos = data["active"], data["qpos"]
        passed = next(e for e in batch["per_episode"] if e["success"])
        timeout = next(
            e
            for e in batch["per_episode"]
            if not (e["success"] or e["fall"] or e["lateral_exit"])
        )
        for episode in (passed, timeout):
            i = episode["episode"]
            end = int(np.flatnonzero(active[:, i])[-1]) + 1
            trajectory = qpos[:end, i]

            def capture(step, _position, _rotation, trajectory=trajectory):
                camera.data.qpos[:] = trajectory[step]
                mujoco.mj_fwdPosition(camera.model, camera.data)
                return camera.capture_current()

            def oracle(xy):
                return course.height(torch.from_numpy(xy)).numpy()

            metrics = replay(
                trajectory[:, :7],
                rays,
                capture,
                oracle,
            )
            unobscured = replay(
                trajectory[:, :7],
                rays,
                lambda _, p, r: terrain_camera.capture_at(p, r),
                oracle,
            )
            results.append(
                {
                    "seed": seed,
                    "episode": i,
                    "completed": episode["success"],
                    **metrics,
                    "terrain_only_same_poses": unobscured,
                }
            )
    return results


def evaluate_walking_logs(directory):
    results = []
    rays = camera_rays()
    for path in sorted(directory.glob("g1_walk_*.npz")):
        with np.load(path) as log:
            tile = str(log["patch_id"])
            config = config_from_id(tile)
            surface = Surface(config)
            poses = log["truth_pose"][::CONTROL_DECIMATION]
            indices = log["camera_index"] // CONTROL_DECIMATION
            ranges = dict(zip(indices, log["ranges"], strict=True))

            def capture(step, _position, _rotation, ranges=ranges):
                return ranges[step]

            metrics = replay(poses, rays, capture, surface.sample)
            terrain_camera = MujocoCamera(terrain_xml(config), rays)
            mujoco.mj_forward(terrain_camera.model, terrain_camera.data)

            def capture_terrain(_step, position, rotation, camera=terrain_camera):
                return camera.capture_at(position, rotation)

            unobscured = replay(
                poses,
                rays,
                capture_terrain,
                surface.sample,
            )
            results.append(
                {
                    "tile": tile,
                    "kind": config.kind,
                    "status": str(log["status"]),
                    "final_x_m": float(log["truth_pose"][-1, 0]),
                    **metrics,
                    "terrain_only_same_poses": unobscured,
                }
            )
    if {result["kind"] for result in results} != set(KINDS):
        raise ValueError("Expected physical walking data for all six terrain families")
    return results


def aggregate(tiles, key):
    totals = {k: sum(tile[key][k] for tile in tiles) for k in tiles[0][key]}
    matched, surface, void = (
        totals[k] for k in ("matched_points", "surface_points", "void_points")
    )
    return {
        **totals,
        "coverage_pct": 100 * matched / surface if surface else None,
        "mae_cm": 100 * totals["abs_error_sum_m"] / matched if matched else None,
        "over_5cm_pct": 100 * totals["over_5cm"] / matched if matched else None,
        "false_surface_pct": 100 * totals["false_surface"] / void if void else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=range(10))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--stairs-run", type=Path)
    parser.add_argument("--walking-logs", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    indices = [(row, col) for row in args.rows for col in range(len(KINDS))]
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=mp.get_context("spawn")
    ) as pool:
        tiles = []
        for tile in pool.map(evaluate_tile, indices):
            tiles.append(tile)
            print(tile["tile"], tile["kind"], tile["rebuild_checks"], flush=True)
    keys = ("all_points", "front_points", "rear_points", "near_edges")
    by_kind = {}
    for kind in KINDS:
        selected = [tile for tile in tiles if tile["kind"] == kind]
        by_kind[kind] = {key: aggregate(selected, key) for key in keys}
    stairs = evaluate_stairs_replay(args.stairs_run) if args.stairs_run else []
    output = {
        "protocol": {
            "split": "validation",
            "pose": "prescribed noise-free poses",
            "control_dt_s": CONTROL_DT,
            "camera_hz": CAMERA_HZ,
            "max_observation_age_steps_inclusive": MAX_AGE_STEPS,
            "edge_probe_cm": 4,
            "edge_height_jump_cm": 3,
        },
        "tiles": tiles,
        "by_kind": by_kind,
        "physical_stair_replays": stairs,
        "physical_stair_summary": {k: aggregate(stairs, k) for k in keys}
        if stairs
        else {},
        "physical_stair_terrain_only_summary": {
            k: aggregate([r["terrain_only_same_poses"] for r in stairs], k)
            for k in keys
        }
        if stairs
        else {},
        "physical_library_walks": evaluate_walking_logs(args.walking_logs)
        if args.walking_logs
        else [],
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
