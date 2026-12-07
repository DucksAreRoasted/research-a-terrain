"""Compare top-down support masks and surface heights in MuJoCo and Newton."""
import argparse
import json
from pathlib import Path

import mujoco
import newton
import numpy as np
import warp as wp
from newton.sensors import SensorCamera

from research_a.paths import RESULTS
from research_a.terrains.generator import atlas_tiles, generate, terrain_xml
from research_a.terrains.geometry import KINDS, CourseConfig


def reference_heights(cfg, xy):
    parts, spawn = generate(cfg)
    q = xy + spawn[:2]
    height = np.full(q.shape[:-1], -np.inf)
    for part in parts:
        vertices = part.top
        edges = np.roll(vertices, -1, axis=0) - vertices
        v = q[..., None, :] - vertices[:, :2]
        inside = np.all(edges[:, 0] * v[..., 1] >= edges[:, 1] * v[..., 0], axis=-1)
        normal = np.cross(edges[0], edges[1])
        plane = vertices[0, 2] - ((q - vertices[0, :2]) @ normal[:2]) / normal[2]
        height[inside] = np.maximum(height[inside], plane[inside])
    return np.where(np.isfinite(height), height, np.nan)


def probe_grid(cfg):
    nx, ny = 111, 57
    # Sub-cell offsets keep probes away from exact mesh seams.
    x = (np.arange(nx) + 0.387) * cfg.size[0] / nx - 0.65
    y = (np.arange(ny) + 0.631) * cfg.size[1] / ny - cfg.size[1] / 2
    return np.stack(np.meshgrid(x, y), axis=-1)


def check_surfaces(xml, xy, expected, device):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ny, nx = xy.shape[:2]
    depth = []
    for point in xy.reshape(-1, 2):
        depth.append(
            mujoco.mj_ray(
                model,
                data,
                np.r_[point, 3.0],
                np.array([0.0, 0.0, -1.0]),
                None,
                True,
                -1,
                np.empty(1, np.int32),
            )
        )
    mj = np.reshape(depth, (ny, nx))
    builder = newton.ModelBuilder()
    builder.add_mjcf(xml, force_show_colliders=True)
    scene = builder.finalize(device=device)
    state = scene.state()
    scene.bvh_refit_shapes(state)
    camera = SensorCamera(scene, load_textures=False)
    bundle = np.zeros((ny, nx, 1, 2, 3), np.float32)
    bundle[:, :, 0, 0, :2] = xy
    bundle[:, :, 0, 1, 2] = -1
    rays = wp.array(bundle, dtype=wp.vec3, device=device)
    poses = wp.array([wp.transform(wp.vec3(0, 0, 3), wp.quat_identity())], dtype=wp.transform, device=device)
    ranges = camera.allocate_image_depth(1, nx, ny)
    ids = camera.allocate_image_shape_index(1, nx, ny)
    camera.update(state, poses, rays, depth_image=ranges, shape_index_image=ids)
    nt = ranges.numpy()[0]
    hit = ids.numpy()[0].astype(np.int64)
    report = {"probes": nx * ny, "void": int(np.isnan(expected).sum())}
    for engine, depth, valid in (
        ("mujoco", mj, mj >= 0),
        ("newton", nt, (hit >= 0) & (hit < scene.shape_count)),
    ):
        mismatch = int(np.sum(valid != np.isfinite(expected)))
        error = float(np.nanmax(np.where(valid, abs(3.0 - depth - expected), np.nan)))
        report[engine] = {"mask_mismatches": mismatch, "max_height_error_m": error}
        if mismatch or not error < 1e-4:
            raise AssertionError((engine, report))
    return report, builder


def check_atlas(difficulty, seed, device):
    cfg = CourseConfig("atlas", difficulty, seed)
    positions = []
    truth = []
    for tile, _, spawn in atlas_tiles(cfg):
        local = probe_grid(tile)
        positions.append(local + spawn[:2])
        truth.append(reference_heights(tile, local))
    report, _ = check_surfaces(terrain_xml(cfg), np.concatenate(positions), np.concatenate(truth), device)
    return report


def check(cfg, device):
    xy = probe_grid(cfg)
    expected = reference_heights(cfg, xy)
    report, builder = check_surfaces(terrain_xml(cfg), xy, expected, device)
    # Drop a small sphere onto an obstacle, and through the widest sampled void.
    parts, spawn = generate(cfg)
    point = parts[-1].top.mean(axis=0) - spawn
    drops = [point]
    if np.isnan(expected).any():
        # Both void courses use axis-aligned blocks. Measure distance to their
        # actual footprints so a sphere never brushes an edge of a narrow stone.
        candidates = xy[np.isnan(expected)] + spawn[:2]
        clearance = np.min(np.minimum(candidates, np.asarray(cfg.size)-candidates), axis=1)
        for part in parts:
            corners = part.top[:, :2]
            outside = np.maximum(corners.min(axis=0)-candidates, candidates-corners.max(axis=0))
            clearance = np.minimum(clearance, np.linalg.norm(np.maximum(outside,0),axis=1))
        drops.append(np.r_[candidates[clearance.argmax()]-spawn[:2], 0.])
    probes = []
    for x, y, z in drops:
        body = builder.add_body(xform=wp.transform(wp.vec3(x, y, z + 0.16), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=0.015)
        probes.append(body)
    dynamics = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(dynamics)
    collision = newton.CollisionPipeline(dynamics)
    contacts = collision.contacts()
    s0, s1 = dynamics.state(), dynamics.state()
    control = dynamics.control()
    for _ in range(100):
        s0.clear_forces()
        collision.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 0.004)
        s0, s1 = s1, s0
    xyz = s0.body_q.numpy()[probes, :3]
    final_surface = reference_heights(cfg, xyz[:1, :2])[0]
    clearance = float(xyz[0, 2] - final_surface)
    if not 0.005 < clearance < 0.04 or (len(probes) == 2 and xyz[1, 2] > -0.55):
        raise AssertionError((cfg.kind, "Newton drop", xyz, clearance))
    report["newton_drop"] = {
        "radius_m": 0.015,
        "supported_clearance_m": clearance,
        "void_final_z_m": float(xyz[1, 2]) if len(probes) == 2 else None,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--difficulty", type=float)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--atlas", action="store_true")
    args = parser.parse_args()
    if args.difficulty is None:
        args.difficulty = 1. if args.atlas else .5
    if args.output is None:
        args.output = RESULTS / "terrains" / ("atlas_checks.json" if args.atlas else "checks.json")
    if args.atlas:
        report = {"atlas": check_atlas(args.difficulty, args.seed, args.device)}
    else:
        report = {kind: check(CourseConfig(kind, args.difficulty, args.seed), args.device) for kind in KINDS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dict(seed=args.seed, difficulty=args.difficulty, terrains=report), indent=2) + "\n"
    )
    print(args.output)
