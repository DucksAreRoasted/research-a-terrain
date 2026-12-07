"""Paired G1 stepping-stone replays with causal depth-based edge clearance."""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from experiments.mapping.hover_audit import VIRTUAL_CENTERS, trajectory, upper_scene
from research_a.paths import RESULTS
from research_a.perception.foothold_mask import clearance
from research_a.perception.memory import TerrainMemory
from research_a.perception.observations import TerrainWindows
from research_a.simulation.sensors import MOUNT, MujocoCamera, camera_rays, yaw_rotation
from research_a.terrains.library import patch_config
from research_a.terrains.surface import Surface

OUTPUT = RESULTS / "stone_edges/padded3"
MODES = ("original", "speed", "bob", "combined")


class DepthView:
    """Depth neighborhoods in a single image, retained for 100 control steps."""

    def __init__(self, local, valid, rot, pos, step, buffer_m, bracket_m):
        self.buffer_m = buffer_m
        self.step, self.rot, self.origin = step, rot, pos + rot @ MOUNT
        self.h, self.w = valid.shape
        self.focal = self.h / (2 * np.tan(np.deg2rad(28)))
        self.c, self.s = np.cos(np.deg2rad(47)), np.sin(np.deg2rad(47))
        # 2x2 pixels bracket the proposed point. Four overlapping 2x2 patches
        # alone would miss the central row/column, so check all nine for the halo.
        corners = [
            local[i : i + self.h - 1, j : j + self.w - 1]
            for i in (0, 1)
            for j in (0, 1)
        ]
        low, high = np.minimum.reduce(corners), np.maximum.reduce(corners)
        self.level = (low[..., 2] + high[..., 2]) / 2 + pos[2]
        ok = np.logical_and.reduce(
            [
                valid[i : i + self.h - 1, j : j + self.w - 1]
                for i in (0, 1)
                for j in (0, 1)
            ]
        )
        width = np.linalg.norm(high[..., :2] - low[..., :2], axis=-1)
        rise = high[..., 2] - low[..., 2]
        self.flat = ok & (rise <= 0.003) & (width <= 0.055)
        self.tight = ok & (rise <= 0.001) & (width <= bracket_m)
        patches = sliding_window_view(self.level, (3, 3))
        self.interior = sliding_window_view(self.flat, (3, 3)).all(axis=(-1, -2)) & (
            patches.max(axis=(-1, -2)) - patches.min(axis=(-1, -2)) <= 0.003
        )

    def evidence(self, points):
        x, y, z = ((points - self.origin) @ self.rot).T
        forward = self.c * x - self.s * z
        depth = np.where(forward > 0.05, forward, 1.0)
        u = np.floor(self.w / 2 - 0.5 - self.focal * y / depth).astype(int)
        v = np.floor(
            self.h / 2 - 0.5 - self.focal * (self.s * x + self.c * z) / depth
        ).astype(int)
        inside = (
            (forward > 0.05) & (u >= 1) & (u < self.w - 2) & (v >= 1) & (v < self.h - 2)
        )
        u, v = u.clip(1, self.w - 3), v.clip(1, self.h - 3)
        weak = (
            inside & self.flat[v, u] & (abs(self.level[v, u] - points[:, 2]) <= 0.003)
        )
        return weak, weak & self.interior[v - 1, u - 1]

    def padded_evidence(self, points):
        # Project the safety buffer around the candidate. Its image bounding
        # rectangle must be covered throughout by short, flat depth brackets.
        x, y, z = ((points - self.origin) @ self.rot).T
        pad = self.buffer_m
        near = self.c * (x - pad) - self.s * z
        far = self.c * (x + pad) - self.s * z
        d0, d1 = np.maximum(0.05, near), np.maximum(0.05, far)
        left = np.maximum((y + pad) / d0, (y + pad) / d1)
        right = np.minimum((y - pad) / d0, (y - pad) / d1)
        u0 = np.floor(self.w / 2 - 0.5 - self.focal * left).astype(int)
        u1 = np.floor(self.w / 2 - 0.5 - self.focal * right).astype(int)
        v_near = self.h / 2 - 0.5 - self.focal * (self.s * (x - pad) + self.c * z) / d0
        v_far = self.h / 2 - 0.5 - self.focal * (self.s * (x + pad) + self.c * z) / d1
        v0 = np.floor(np.minimum(v_near, v_far)).astype(int)
        v1 = np.floor(np.maximum(v_near, v_far)).astype(int)
        ok = (
            (near > 0.05)
            & (u0 >= 0)
            & (u1 < self.w - 1)
            & (v0 >= 0)
            & (v1 < self.h - 1)
            & (u1 - u0 <= 2)
            & (v1 - v0 <= 2)
        )
        idx = np.flatnonzero(ok)
        if len(idx):
            for dv in range(3):
                v = np.minimum(v0[idx] + dv, v1[idx])
                for du in range(3):
                    u = np.minimum(u0[idx] + du, u1[idx])
                    ok[idx] &= self.tight[v, u] & (
                        abs(self.level[v, u] - points[idx, 2]) <= 0.001
                    )
        return ok


def comparison_masks(xy, h, distance, views):
    observed = np.isfinite(h)
    fixed = observed & (distance > 0.04 + 1e-9)
    candidates = np.flatnonzero(observed & ~fixed)
    points = np.column_stack((xy[candidates], h[candidates]))
    weak = np.zeros(len(points), bool)
    first = np.full(len(points), -1000)
    repeat = np.zeros(len(points), bool)
    weak_first = np.full(len(points), -1000)
    weak_count = np.zeros(len(points), int)
    corroborated = np.zeros(len(points), bool)
    for view in views:
        near, interior = view.evidence(points)
        weak |= near
        weak_count += near
        weak_first = np.where(near & (weak_first < 0), view.step, weak_first)
        corroborated |= near & (weak_count >= 3) & (view.step - weak_first >= 10)
        repeat |= interior & (first >= 0) & (view.step - first >= 5)
        first = np.where(interior & (first < 0), view.step, first)
    adapt = fixed.copy()
    adapt[candidates] = repeat | (weak & (distance[candidates] > 0.02 + 1e-9))
    multiview = adapt.copy()
    multiview[candidates] |= corroborated
    return fixed, adapt, multiview


def adaptive_footholds(xy, h, distance, views):
    """Confirm flat support around each point, requiring a second view near edges."""
    observed = np.isfinite(h)
    # Even a wide coarse clearance can overlook a narrow gap. Require positive
    # image evidence for every accepted point, including the fixed-mask interior.
    idx = np.flatnonzero(observed)
    world = np.column_stack((xy[idx], h[idx]))
    stamp = np.full(len(idx), -1)
    safe = np.zeros(len(idx), bool)
    interior = distance[idx] > 0.02 + 1e-9
    for view in views:
        remaining = np.flatnonzero(~safe)
        if not len(remaining):
            break
        matched = remaining[view.padded_evidence(world[remaining])]
        prior = stamp[matched]
        safe[matched] = interior[matched] | ((prior >= 0) & (view.step - prior >= 5))
        stamp[matched] = np.where(prior < 0, view.step, prior)
    certified = np.zeros_like(observed)
    certified[idx] = safe
    return certified


def traced_writes(history, points, geom, camera, pitch):
    if not len(points):
        return
    bins = np.floor(points[:, :2] / pitch).astype(int)
    order = np.lexsort((-points[:, 2], bins[:, 1], bins[:, 0]))
    winners = order[np.r_[True, np.any(np.diff(bins[order], axis=0), axis=1)]]
    ids = geom[winners]
    tops = camera.data.geom_xpos[ids, 2] + camera.model.geom_size[ids, 2]
    for key, point, top in zip(bins[winners], points[winners], tops):
        history[tuple(key)] = (point, point[2] < top - 1e-5)


def world_centers(pos, rot):
    # Stable, uniformly weighted physical cells in the union of both virtual windows.
    base = np.floor(pos[:2] / 0.02).astype(int)
    offsets = np.arange(-34, 35)
    ix, iy = np.meshgrid(offsets + base[0], offsets + base[1], indexing="ij")
    keys = np.column_stack((ix.ravel(), iy.ravel()))
    xy = (keys + 0.5) * 0.02
    local = (xy - pos[:2]) @ rot[:2, :2]
    keep = (abs(local[:, 0]) <= 0.4) & (abs(local[:, 1]) <= 0.51)
    return keys[keep], xy[keep]


def footprints(values, count):
    return sliding_window_view(values[:count].reshape(2, 40, 40), (10, 4), axis=(1, 2))


def run(mode, split, row, out, buffer_mm, bracket_mm):
    cfg = patch_config(split, row, 3)
    surface, rays = Surface(cfg), camera_rays()
    camera = MujocoCamera(upper_scene(cfg), rays)
    t, xyz, yaw = trajectory(
        "s_curve",
        variable_speed=mode in ("speed", "combined"),
        bob=mode in ("bob", "combined"),
    )
    memory = TerrainMemory(max_age_steps=100, cell_size=0.02)
    soles = TerrainWindows(100).soles
    views, history, physical, source_dist = deque(), {}, {}, []
    names = ("raw", "fixed0", "fixed2", "fixed4", "halo_only", "unpadded", "adaptive")
    counts = {k: {"support": 0, "void": 0} for k in names}
    totals = {"support": 0, "void": 0, "wall": 0, "top": 0}
    sole_counts = {
        k: {"correct": 0, "false": 0} for k in ("fixed2", "fixed4", "adaptive")
    }
    sole_true = 0
    frames = {k: [] for k in ("raw", "fixed4", "adaptive", "truth", "zone")}
    for j, (pos, angle) in enumerate(zip(xyz, yaw)):
        rot = yaw_rotation(angle)
        basis = rot[:2, :2].T
        step = int(np.floor(t[j] * 50 + 1e-8))
        image = camera.capture(pos, angle)
        local = MOUNT + rays * image[..., None]
        world = local @ rot.T + pos
        # Reproduce original arithmetic (including bin-boundary rounding).
        planar = (world[..., :2] - pos[:2]) @ basis.T
        valid = (
            (image > 0.05)
            & (image < 4.0)
            & (planar[..., 0] >= 0)
            & (planar[..., 0] < 3)
            & (abs(planar[..., 1]) < 1.5)
        )
        points = world[valid]
        memory.update(points, t[j], step)
        views.append(
            DepthView(local, valid, rot, pos, step, buffer_mm / 1000, bracket_mm / 1000)
        )
        while views[0].step < step - 100:
            views.popleft()
        centers = VIRTUAL_CENTERS @ basis + pos[:2]
        feet = soles @ basis + centers[:, None, None, :]
        n = feet.size // 2
        keys, phys_xy = world_centers(pos, rot)
        xy = np.vstack((feet.reshape(-1, 2), phys_xy))
        h, _ = memory.sample(xy, t[j], step)
        d = clearance(memory, xy, t[j], step, 0.04)
        fixed, halo_only, unpadded = comparison_masks(xy, h, d, views)
        adapt = adaptive_footholds(xy, h, d, views)
        # These scoring labels never enter the map or decisions.
        truth = surface.sample(xy)
        zone = surface.zone(xy)
        supported, void = np.isfinite(truth) & zone, np.isnan(truth) & zone
        totals["support"] += int(supported[:n].sum())
        totals["void"] += int(void[:n].sum())
        masks = {
            "raw": np.isfinite(h),
            "fixed0": np.isfinite(h) & (d > 1e-9),
            "fixed2": np.isfinite(h) & (d > 0.02 + 1e-9),
            "fixed4": fixed,
            "halo_only": halo_only,
            "unpadded": unpadded,
            "adaptive": adapt,
        }
        for k, mask in masks.items():
            counts[k]["support"] += int((mask[:n] & supported[:n]).sum())
            counts[k]["void"] += int((mask[:n] & void[:n]).sum())
        for k, arr in {
            "raw": h,
            "fixed4": fixed,
            "adaptive": adapt,
            "truth": truth,
            "zone": zone,
        }.items():
            frames[k].append(arr[:n].reshape(feet.shape[:-1]))
        # 10x4 sampled rectangle spans 18x6 cm, oriented along the current heading.

        landable = footprints(supported, n).all(axis=(-1, -2))
        in_zone = footprints(zone, n).all(axis=(-1, -2))
        sole_true += int(landable.sum())
        heights = footprints(h, n)
        flat = heights.max(axis=(-1, -2)) - heights.min(axis=(-1, -2)) <= 0.04
        for k, tally in sole_counts.items():
            ok = footprints(masks[k], n).all(axis=(-1, -2)) & flat & in_zone
            tally["correct"] += int((ok & landable).sum())
            tally["false"] += int((ok & ~landable).sum())
        for key, real, a, b, c in zip(
            keys[zone[n:]],
            supported[n:][zone[n:]],
            fixed[n:][zone[n:]],
            adapt[n:][zone[n:]],
            masks["fixed2"][n:][zone[n:]],
        ):
            key = tuple(key)
            physical[key] = (
                physical.get(key, 0)
                | int(real)
                | (int(a) << 1)
                | (int(b) << 2)
                | (int(c) << 3)
            )
        if mode == "original":
            traced_writes(
                history, points, camera.ids.reshape(valid.shape)[valid], camera, 0.02
            )
            bad = xy[:n][np.isfinite(h[:n]) & void[:n]]
            for pt, cell in zip(bad, np.floor(bad / 0.02).astype(int)):
                hit, wall = history[tuple(cell)]
                totals["wall" if wall else "top"] += 1
                source_dist.append(np.linalg.norm(pt - hit[:2]))
    bits = np.array(list(physical.values()))
    phys = {
        "support": int(((bits & 1) > 0).sum()),
        "void": int(((bits & 1) == 0).sum()),
    }
    for name, bit in [("fixed4", 2), ("adaptive", 4), ("fixed2", 8)]:
        phys[name] = {
            "support": int(((bits & bit != 0) & (bits & 1 != 0)).sum()),
            "void": int(((bits & bit != 0) & (bits & 1 == 0)).sum()),
        }
    if mode != "original":
        del totals["wall"], totals["top"]
    stats = {
        "buffer_mm": buffer_mm,
        "bracket_mm": bracket_mm,
        "seed": cfg.seed,
        "mode": mode,
        "totals": totals,
        "counts": counts,
        "physical_2cm_cells": phys,
        "footprint_supported": sole_true,
        "footprint": sole_counts,
        "source_distance_cm": (np.percentile(source_dist, [50, 95, 100]) * 100).tolist()
        if source_dist
        else None,
    }
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{split}_{row}_{mode}"
    (out / (stem + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    if mode in ("original", "combined") and split == "test":
        np.savez_compressed(
            out / (stem + ".npz"),
            xyz=xyz,
            t=t,
            yaw=yaw,
            **{
                k: np.asarray(v, dtype="f" if k in ("truth", "raw") else bool)
                for k, v in frames.items()
            },
        )
    print(stem, totals, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--row", type=int, default=9)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--buffer-mm", type=float, default=3)
    p.add_argument("--bracket-mm", type=float, default=50)
    a = p.parse_args()
    if a.buffer_mm <= 0 or a.bracket_mm <= 0:
        p.error("Buffer and bracket dimensions must be positive")
    run(a.mode, a.split, a.row, a.output, a.buffer_mm, a.bracket_mm)
