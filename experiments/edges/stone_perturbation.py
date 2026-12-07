"""Stress-test the frozen stepping-stone foothold rule on a single paired S replay."""
import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.edges.stone_edge_audit import DepthView, adaptive_footholds, footprints
from experiments.mapping.hover_audit import VIRTUAL_CENTERS, upper_scene
from research_a.paths import RESULTS
from research_a.perception.foothold_mask import clearance
from research_a.perception.memory import TerrainMemory
from research_a.perception.observations import TerrainWindows
from research_a.simulation.sensors import MOUNT, MujocoCamera, camera_rays, yaw_rotation
from research_a.terrains.library import patch_config
from research_a.terrains.surface import Surface

OUT = RESULTS / "stone_perturbation"
BASE = RESULTS / "stone_edges/padded3/test_9_combined.npz"
YAW_DEG_PER_MM = 0.025


def foot_xy(soles, pos, rot):
    basis = rot[:2, :2].T
    centers = VIRTUAL_CENTERS @ basis + pos[:2]
    return soles @ basis + centers[:, None, None, :]


def recorded_trajectory():
    # Reproduce the exact sampling times of the source audit, including legacy runs.
    with np.load(RESULTS / "stone_edges/stepping_stones/s_curve_speed_bob.npz") as log:
        return log["t"], log["xyz"], log["yaw"]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = patch_config("test", 9, 3)
    _t, xyz, yaw = recorded_trajectory()
    camera = MujocoCamera(upper_scene(cfg), camera_rays())
    images = np.stack([camera.capture(p, a) for p, a in zip(xyz, yaw)])
    # Recover full precision before adding sub-millimetre noise.
    with np.load(
        RESULTS / "stone_edges/stepping_stones/s_curve_speed_bob.npz"
    ) as recorded:
        np.testing.assert_array_equal(images.astype("f"), recorded["depth"])
        np.testing.assert_array_equal(xyz, recorded["xyz"])
    np.save(OUT / "clean_ranges.npy", images)
    with np.load(BASE) as prev:
        np.testing.assert_array_equal(xyz, prev["xyz"])
        # score at true world positions, even when the estimated map frame drifts.
        surface = Surface(cfg)
        soles = TerrainWindows(100).soles
        xy = np.stack([foot_xy(soles, p, yaw_rotation(a)) for p, a in zip(xyz, yaw)])
        np.testing.assert_array_equal(surface.sample(xy).astype("f"), prev["truth"])
        np.testing.assert_array_equal(surface.zone(xy), prev["zone"])


def unique_sole_count(mask):
    # Two y offsets differ by exactly 11 samples. OR overlapping placements.
    merged = np.zeros((mask.shape[1], mask.shape[2] + 11), bool)
    merged[:, 11:] = mask[0]
    merged[:, :-11] |= mask[1]
    return int(merged.sum())


def replay(job):
    rate, sigma, seed = job
    stem = f"d{rate:g}_n{sigma:g}_s{seed}"
    dest = OUT / (stem + ".json")
    rng = np.random.default_rng(seed)
    images = np.load(OUT / "clean_ranges.npy", mmap_mode="r")
    t, xyz, yaw = recorded_trajectory()
    if len(images) != len(t):
        raise ValueError("Regenerate clean_ranges.npy for this camera rate")
    # Initially aligned. Smooth accumulated world-y translation and yaw drift.
    est = xyz.copy()
    est[:, 1] += t * rate * 0.001
    est_yaw = yaw + np.deg2rad(t * rate * YAW_DEG_PER_MM)
    memory = TerrainMemory(max_age_steps=100, cell_size=0.02)
    views, rays, soles = deque(), camera_rays(), TerrainWindows(100).soles
    with np.load(BASE) as prev:
        truth, zones = prev["truth"], prev["zone"]
        clean_masks = prev["adaptive"] if rate == sigma == 0 else None
    counts = {
        k: 0
        for k in (
            "void",
            "false_point",
            "true_sole",
            "ok_sole",
            "false_sole",
            "area_true_cells",
            "area_ok_cells",
            "area_frames",
        )
    }
    events = {}
    for j, (pos, angle, depth) in enumerate(zip(est, est_yaw, images)):
        rot = yaw_rotation(angle)
        image = (
            depth + (sigma * 0.001) * rng.standard_normal(depth.shape)
            if sigma
            else depth
        )
        local = MOUNT + rays * image[..., None]
        world = local @ rot.T + pos
        planar = (world[..., :2] - pos[:2]) @ rot[:2, :2]
        valid = (
            (image > 0.05)
            & (image < 4)
            & (planar[..., 0] >= 0)
            & (planar[..., 0] < 3)
            & (abs(planar[..., 1]) < 1.5)
        )
        step = int(np.floor(t[j] * 50 + 1e-8))
        memory.update(world[valid], t[j], step)
        views.append(DepthView(local, valid, rot, pos, step, 0.003, 0.050))
        while views[0].step < step - 100:
            views.popleft()
        xy = foot_xy(soles, pos, rot).reshape(-1, 2)
        h, _ = memory.sample(xy, t[j], step)
        distance = clearance(memory, xy, t[j], step, 0.04)
        ok = adaptive_footholds(xy, h, distance, views).reshape(2, 40, 40)
        if clean_masks is not None:
            np.testing.assert_array_equal(ok, clean_masks[j])
        zone = zones[j]
        support = np.isfinite(truth[j]) & zone
        void = ~np.isfinite(truth[j]) & zone
        false = void & ok
        n = len(h)
        h_rect = footprints(h, n)
        true_sole = footprints(support.ravel(), n).all(axis=(-1, -2))
        in_zone = footprints(zone.ravel(), n).all(axis=(-1, -2))
        sole = (
            footprints(ok.ravel(), n).all(axis=(-1, -2))
            & in_zone
            & (h_rect.max(axis=(-1, -2)) - h_rect.min(axis=(-1, -2)) <= 0.04)
        )
        counts["void"] += int(void.sum())
        counts["false_point"] += int(false.sum())
        counts["true_sole"] += int(true_sole.sum())
        counts["ok_sole"] += int((sole & true_sole).sum())
        counts["false_sole"] += int((sole & ~true_sole).sum())
        counts["area_true_cells"] += unique_sole_count(true_sole)
        counts["area_ok_cells"] += unique_sole_count(sole & true_sole)
        counts["area_frames"] += int(true_sole.any())
        for kind, mask in [("point", false), ("sole", sole & ~true_sole)]:
            if kind in events or not mask.any():
                continue
            side, i, k = map(int, np.argwhere(mask)[0])
            # A sole index denotes its lower left corner; select a real void query within it.
            if kind == "sole":
                di, dk = np.argwhere(false[side, i : i + 10, k : k + 4])[0]
                i, k = int(i + di), int(k + dk)
            gtxy = foot_xy(soles, xyz[j], yaw_rotation(yaw[j]))
            pt = gtxy[side, i, k]
            events[kind] = {
                "frame": j,
                "t": float(t[j]),
                "step": step,
                "side": ["L", "R"][side],
                "index": [side, i, k],
                "true_xy_m": pt.tolist(),
                "estimated_xy_m": xy.reshape(2, 40, 40, 2)[side, i, k].tolist(),
                "assigned_height_m": float(h.reshape(2, 40, 40)[side, i, k]),
                "drift_mm": float(t[j] * rate),
                "yaw_drift_deg": float(t[j] * rate * YAW_DEG_PER_MM),
                "false_points_in_frame": int(false.sum()),
                "false_soles_in_frame": int((sole & ~true_sole).sum()),
            }
            np.savez_compressed(
                OUT / f"{stem}_{kind}.npz",
                frame=j,
                t=t[j],
                xyz=xyz[j],
                yaw=yaw[j],
                est_xyz=pos,
                est_yaw=angle,
                index=[side, i, k],
                truth=truth[j],
                zone=zone,
                height=h.reshape(2, 40, 40),
                allowed=ok,
                sole=sole,
                true_sole=true_sole,
                gt_xy=gtxy,
            )
    stats = {
        "rate_mm_s": rate,
        "yaw_rate_deg_s": rate * YAW_DEG_PER_MM,
        "range_sigma_mm": sigma,
        "noise_seed": seed,
        "counts": counts,
        "first": events,
        "sole_retained_pct": 100 * counts["ok_sole"] / counts["true_sole"],
        "mean_unique_area_m2": counts["area_ok_cells"] * 0.0004 / counts["area_frames"],
        "mean_true_area_m2": counts["area_true_cells"] * 0.0004 / counts["area_frames"],
    }
    if clean_masks is not None:
        assert (
            counts["void"],
            counts["false_point"],
            counts["true_sole"],
            counts["ok_sole"],
        ) == (262504, 0, 74261, 56888)
    dest.write_text(json.dumps(stats, indent=2) + "\n")
    print(
        stem, counts["false_point"], counts["ok_sole"], counts["false_sole"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--rates", type=float, nargs="+", default=[0])
    p.add_argument("--sigmas", type=float, nargs="+", default=[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.prepare:
        prepare()
    jobs = [
        (d, s, seed)
        for d in a.rates
        for s in a.sigmas
        for seed in (a.seeds if s else a.seeds[:1])
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(replay, jobs))
