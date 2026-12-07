"""Matched depth replay on the G1 trench trial; geometry is used only in scoring/diagnostics."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from research_a.paths import RESULTS
from research_a.perception.foothold_mask import clearance
from research_a.perception.frames import heading
from research_a.perception.memory import TerrainMemory
from research_a.perception.observations import DenseObservations
from research_a.robots.g1 import FEET_NAMES, PLAYGROUND
from research_a.simulation.sensors import MOUNT, camera_rays
from research_a.simulation.walking import walking_scene
from research_a.terrains.geometry import CourseConfig
from research_a.terrains.surface import Surface

RADII = (0.02, 0.04, 0.06)


def query_xy(grids, pose, joints, basis):
    grids.fk.qpos[:7] = pose
    grids.fk.qpos[7:] = joints
    mujoco.mj_kinematics(grids.model, grids.fk)
    centers = grids.fk.geom_xpos[grids.foot_ids, :2]
    return grids.soles @ basis + centers[:, None, None, :]


def write(memory, wall_history, points, planar, true_source_z, t, step):
    keep = (planar[:, 0] >= 0) & (planar[:, 0] < 3) & (abs(planar[:, 1]) < 1.5)
    points = points[keep]
    memory.update(points, t, step)
    # Trace the same winning return as maximum.at; the latest frame overwrites each bin.
    # Labels below never participate in height fusion or the landing decision.
    if not len(points):
        return
    key = np.floor(points[:, :2] / memory.cell_size).astype(int)
    order = np.lexsort((-points[:, 2], key[:, 1], key[:, 0]))
    first = np.r_[True, np.any(np.diff(key[order], axis=0), axis=1)]
    winner = order[first]
    for k, side in zip(key[winner], true_source_z[keep][winner] < -0.001):
        wall_history[tuple(k)] = side


def replay(name, raw, maps, grids, *, pitch=0.02):
    mem = TerrainMemory(max_age_steps=int(maps["max_age_steps"]), cell_size=pitch)
    walls = {}
    out = {k: [] for k in ("height", "age", "clearance", "wall")}
    rays = camera_rays()
    for j, i in enumerate(raw["camera_index"]):
        gt = raw["truth_pose"][i]
        est = maps["estimated_pose"][j]
        pose = gt.copy() if name in ("truth", "estimated_xy_only") else est.copy()
        if name == "estimated_xy_only":
            pose[:2] = est[:2]
        elif name == "truth_xy_only":
            pose[:2] = gt[:2]
        rot, basis = heading(pose)
        image = raw["ranges"][j]
        valid = (image > 0.05) & (image < 4.0)
        local = MOUNT + rays[valid] * image[valid, None]
        points = local @ rot.T + pose[:3]
        true_source_z = (local @ heading(gt)[0].T + gt[:3])[:, 2]
        t, step = raw["t"][i], raw["control_step"][i]
        write(mem, walls, points, (points[:, :2] - pose[:2]) @ basis.T, true_source_z, t, step)
        xy = query_xy(grids, pose, raw["q"][i], basis)
        h, age = mem.sample(xy, t, step)
        out["height"].append(h)
        out["age"].append(age)
        out["clearance"].append(clearance(mem, xy, t, step, max(RADII)))
        keys = np.floor(xy.reshape(-1, 2) / pitch).astype(int)
        out["wall"].append(
            np.array([walls.get(tuple(key), False) for key in keys]).reshape(h.shape) & np.isfinite(h)
        )
    return {k: np.array(v) for k, v in out.items()}


def stats(allowed, zone, truth):
    support = zone & np.isfinite(truth)
    void = zone & ~np.isfinite(truth)
    return dict(
        false=int((allowed & void).sum()),
        void=int(void.sum()),
        retained=int((allowed & support).sum()),
        support=int(support.sum()),
    )


def footprints(raw, maps, grids, surface, audit):
    ans = []
    for e in audit["events"]:
        if not e["in_zone"]:
            continue
        i = np.abs(raw["t"] - e["t_s"]).argmin()
        j = np.searchsorted(raw["camera_index"], i) - 1
        k = raw["camera_index"][j]
        side = FEET_NAMES.index(e["side"])
        gid = grids.foot_ids[side]
        fk = grids.fk
        fk.qpos[:7] = raw["truth_pose"][i]
        fk.qpos[7:] = raw["q"][i]
        mujoco.mj_kinematics(grids.model, fk)
        a, b, c = grids.model.geom_size[gid]
        u, v = np.meshgrid(np.linspace(-a, a, 19), np.linspace(-b, b, 7), indexing="ij")
        sole = (
            np.stack([u, v, np.full_like(u, -c)], axis=-1) @ fk.geom_xmat[gid].reshape(3, 3).T
            + fk.geom_xpos[gid]
        )
        basis = heading(raw["truth_pose"][k])[1]
        loc = (sole[..., :2] - raw["foot_center_world"][k, side, :2]) @ basis.T
        ij = np.floor((loc + 0.4) / 0.02).astype(int)
        assert np.all((ij >= 0) & (ij < 40))
        ans.append((e, j, side, ij, loc, surface.sample(sole[..., :2])))
    return ans


def main(directory, output):
    (raw_path,) = directory.glob("g1_walk_*_c??.npz")
    raw = dict(np.load(raw_path))
    maps = dict(np.load(raw_path.with_name(raw_path.stem + "_mujoco_maps.npz")))
    cfg = CourseConfig(**json.loads(str(raw["course_json"])))
    assert cfg.kind == "gaps"
    grids = DenseObservations(mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND, course=cfg)), 100)
    audit = json.loads((directory / "audit.json").read_text())
    surface = Surface(cfg)
    idx = raw["camera_index"]
    xy = np.stack(
        [
            grids.soles @ heading(raw["truth_pose"][i])[1] + raw["foot_center_world"][i, :, None, None, :2]
            for i in idx
        ]
    )
    gt = surface.sample(xy)
    zone = surface.zone(xy)
    void = zone & ~np.isfinite(gt)
    np.testing.assert_allclose(gt, np.load(directory / "surface_truth.npz")["feet"], equal_nan=True)
    events = footprints(raw, maps, grids, surface, audit)
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    saved = {}
    false = {}
    edges = np.unique(
        [
            x
            for part in surface.parts
            for x in (part.top[:, 0].min() - surface.spawn[0], part.top[:, 0].max() - surface.spawn[0])
        ]
    )
    edge_dist = np.min(abs(xy[..., 0, None] - edges), axis=-1)
    for name in ("estimated", "truth", "truth_1cm", "estimated_xy_only", "truth_xy_only"):
        run = replay(
            "truth" if name == "truth_1cm" else name,
            raw,
            maps,
            grids,
            pitch=0.01 if name == "truth_1cm" else 0.02,
        )
        h = run["height"]
        valid = np.isfinite(h)
        dist = run["clearance"]
        if name == "estimated":
            ref = maps["dense_feet_height"] + maps["estimated_pose"][:, 2, None, None, None]
            np.testing.assert_allclose(ref, h, atol=1e-7, equal_nan=True)
        false[name] = valid & void
        scores[name] = {
            "baseline": stats(valid, zone, gt),
            "wall_returns_over_void": int((false[name] & run["wall"]).sum()),
        }
        if false[name].any():
            scores[name]["max_false_distance_to_boundary_cm"] = float(100 * edge_dist[false[name]].max())
            scores[name]["false_farther_than_2cm"] = int((false[name] & (edge_dist > 0.02)).sum())
        for radius in RADII:
            scores[name][f"{radius * 100:.0f}cm"] = stats(valid & (dist > radius + 1e-9), zone, gt)
        scores[name]["landings"] = []
        for e, j, side, ij, loc, foot_gt in events:
            key = (j, side, ij[..., 0], ij[..., 1])
            obs = h[key]
            known = np.isfinite(obs)
            raw_level = bool(known.all() and np.ptp(obs) <= 0.04)
            record = dict(
                touchdown=e["t_s"],
                foot=e["side"],
                frame=float(maps["t"][j]),
                risk=e["truth_footprint"] == "risk",
                true_void_samples=int(np.isnan(foot_gt).sum()),
                footprint_samples=int(foot_gt.size),
                finite_samples=int(known.sum()),
                age_s=[float(x) for x in (np.nanmin(run["age"][key]), np.nanmax(run["age"][key]))]
                if known.any()
                else [],
                raw_level=raw_level,
                allow={f"{r * 100:.0f}cm": bool(raw_level and (dist[key] > r + 1e-9).all()) for r in RADII},
            )
            scores[name]["landings"].append(record)
            if str(raw["patch_id"]) == "test_r09_c02" and abs(e["t_s"] - 4.122) < 0.0001:
                saved.update(truth_surface=gt[j, side], sole_local=loc, foot_gt=foot_gt)
                saved[name + "_height"] = h[j, side]
                saved[name + "_clearance"] = dist[j, side]
                record["unmarked_foot_samples_4cm"] = int((known & (dist[key] > 0.04 + 1e-9)).sum())
                record["wall_samples"] = int(run["wall"][key].sum())
                record["height_range_cm"] = [float(x * 100) for x in (np.nanmin(obs), np.nanmax(obs))]
                record["pose_error_cm"] = (
                    (maps["estimated_pose"][j, :3] - maps["truth_pose"][j, :3]) * 100
                ).tolist()
                scores[name]["event_window"] = stats(valid[j, side], zone[j, side], gt[j, side])
                scores[name]["event_window_4cm"] = stats(
                    (valid & (dist > 0.04 + 1e-9))[j, side], zone[j, side], gt[j, side]
                )
        if name == "estimated":
            # Separate decision layer; original observations keep their metric height.
            np.savez_compressed(
                output / "estimated_foothold.npz",
                t=maps["t"],
                height_world=h.astype("f"),
                allowed=valid & (dist > 0.04 + 1e-9),
                observed=valid,
            )
    scores["paired"] = {
        "both": int((false["truth"] & false["estimated"]).sum()),
        "estimated_only": int((false["estimated"] & ~false["truth"]).sum()),
        "truth_only": int((false["truth"] & ~false["estimated"]).sum()),
    }
    assert scores["estimated"]["baseline"]["false"] == audit["feet"]["finite_over_void"]
    if saved:
        np.savez_compressed(output / "event.npz", **saved)
    (output / "ablation.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=RESULTS / "six_terrain_audit/gaps")
    args = p.parse_args()
    main(args.directory, args.directory / "ablation")
