"""Exposed course rims and differentiable finite-cylinder penalties.

Course patches are closed convex prisms with a planar top. Work on those
original polygons, before mesh triangulation creates artificial diagonals.
"""

from collections import defaultdict

import numpy as np
import torch

from research_a.terrains.geometry import BOTTOM

EPS = 1e-8


def _merge(lines):
    groups = defaultdict(list)
    for a, b in lines:
        direction = b - a
        length = np.linalg.norm(direction)
        if length < EPS:
            continue
        direction /= length
        if direction[np.argmax(abs(direction))] < 0:
            direction *= -1
        origin = a - direction * (a @ direction)
        key = tuple(np.round(np.r_[direction, origin], 8))
        lo, hi = sorted((a @ direction, b @ direction))
        groups[key].append((lo, hi))
    result = []
    for key, intervals in groups.items():
        direction, origin = np.asarray(key).reshape(2, 3)
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1] + EPS:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        result.extend(
            origin + np.array(interval)[:, None] * direction for interval in merged
        )
    return np.asarray(result).reshape(-1, 2, 3)


def exposed_rims(parts, sharp_degrees=70.0):
    """Clip away buried and continuous boundaries, including partial overlaps.

    For each top edge, intersect its parameter interval with the half spaces
    of nearby patches. A higher surface hides the rim. A level neighbour
    suppresses a seam only if it extends to the outside of this polygon.
    """
    tops = [np.asarray(p.top, float) for p in parts if p.top[:, 2].max() > BOTTOM + EPS]
    if not tops:
        return np.empty((0, 2, 3))
    lower = np.array([p.min(0) for p in tops])
    upper = np.array([p.max(0) for p in tops])
    normals, planes = [], []
    for p in tops:
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= np.linalg.norm(n)
        if n[2] <= 0:
            raise ValueError("Expected counterclockwise top faces")
        normals.append(n)
        d = np.roll(p, -1, axis=0) - p
        inward = np.column_stack((-d[:, 1], d[:, 0], np.zeros(len(d))))
        inward /= np.linalg.norm(inward, axis=1, keepdims=True)
        planes.append((inward, (inward * p).sum(1)))
    lines = []
    cosine = np.cos(np.deg2rad(sharp_degrees))
    for i, p in enumerate(tops):
        for k, (a, b) in enumerate(zip(p, np.roll(p, -1, axis=0))):
            delta = b - a
            outside = -planes[i][0][k]
            possible = (upper >= np.minimum(a, b) - EPS).all(1) & (
                lower[:, :2] <= np.maximum(a, b)[:2] + EPS
            ).all(1)
            hidden = []
            for j in np.flatnonzero(possible):
                if j == i:
                    continue
                n = normals[j]
                m, c = planes[j]
                # Positive means inside the footprint and below the top.
                f = np.r_[m @ a - c, n @ (tops[j][0] - a)]
                slope = np.r_[m @ delta, -n @ delta]
                parallel = abs(slope) < EPS
                if (parallel & (f < -EPS)).any():
                    continue
                if parallel[-1] and abs(f[-1]) < EPS:
                    boundary = parallel[:-1] & (abs(f[:-1]) < EPS)
                    if (m[boundary] @ outside < -EPS).any() or n @ normals[i] < cosine:
                        continue
                up, down = slope > EPS, slope < -EPS
                lo = (-f[up] / slope[up]).max(initial=0.0)
                hi = (-f[down] / slope[down]).min(initial=1.0)
                if hi > lo:
                    hidden.append((lo, hi))
            start = 0.0
            for lo, hi in sorted(hidden) + [(1.0, 1.0)]:
                if lo > start + EPS:
                    lines.append((a + start * delta, a + lo * delta))
                start = max(start, hi)
    return _merge(lines)


def encode(lines):
    lines = np.asarray(lines).reshape(-1, 2, 3)
    d = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(d, axis=1, keepdims=True)
    if (length < EPS).any():
        raise ValueError("Degenerate rim")
    return np.concatenate((lines.mean(1), d / length, length / 2), axis=1)


def penetration(points, cylinders, radius):
    """Interior distance to the closest side or flat cap. Padding has length zero."""
    delta = points - cylinders[..., :3]
    axis = cylinders[..., 3:6]
    axial = (delta * axis).sum(-1)
    radial = torch.linalg.vector_norm(delta - axial[..., None] * axis, dim=-1)
    return torch.minimum(radius - radial, cylinders[..., 6] - axial.abs()).relu()


class EdgeIndex:
    """Fixed-width XY shortlist. Recompute only the winning primitive with gradients."""

    def __init__(self, lines, device, radius=0.05, cell=0.25, dtype=torch.float32):
        if min(radius, cell) <= 0:
            raise ValueError("Positive radius and bin size required")
        self.radius, self.cell = radius, cell
        lines = np.asarray(lines).reshape(-1, 2, 3)
        bins = defaultdict(list)
        for i, line in enumerate(lines, 1):
            lo = np.floor((line[:, :2].min(0) - radius) / cell).astype(int)
            hi = np.floor((line[:, :2].max(0) + radius) / cell).astype(int)
            for x in range(lo[0], hi[0] + 1):
                for y in range(lo[1], hi[1] + 1):
                    bins[x, y].append(i)
        keys = np.array(list(bins) or [(0, 0)])
        lo = keys.min(0) - 1
        size = keys.max(0) - lo + 2
        ids = np.zeros((*size, max(map(len, bins.values()), default=1)), np.int32)
        for key, values in bins.items():
            ids[tuple(key - lo)][: len(values)] = values
        self.ids = torch.as_tensor(ids, device=device)
        self.origin = tuple(map(int, lo))
        self.lo = torch.as_tensor(lo, device=device)
        self.cylinders = torch.as_tensor(
            np.vstack((np.zeros((1, 7)), encode(lines))), device=device, dtype=dtype
        )

    def depth(self, points):
        if (
            points.is_cuda
            and points.dtype == torch.float32
            and self.cylinders.dtype == torch.float32
        ):
            from research_a.online.hiking_cuda import rim_depth

            return rim_depth(
                points, self.ids, self.cylinders, *self.origin, self.cell, self.radius
            )[0]
        return self.reference_depth(points)

    def reference_depth(self, points):
        with torch.no_grad():
            xy = torch.floor(points[..., :2] / self.cell).long() - self.lo
            ids = self.ids[
                xy[..., 0].clamp(0, self.ids.shape[0] - 1),
                xy[..., 1].clamp(0, self.ids.shape[1] - 1),
            ]
            depths = penetration(points.unsqueeze(-2), self.cylinders[ids], self.radius)
            winner = ids.gather(-1, depths.argmax(-1, keepdim=True)).squeeze(-1)
        return penetration(points, self.cylinders[winner], self.radius)

    def reward(self, previous, current, dt=0.02, weight=4.0, epsilon=1e-3):
        speed = torch.linalg.vector_norm((current - previous) / dt, dim=-1)
        depth = self.depth(current)
        return -weight * (depth * (speed + epsilon)).sum((-1, -2)), depth


def foot_volume(model):
    """Two layers within five longitudinal collision capsules per foot.

    Use inner rails and both outer forefoot rails. Coordinates relative to
    FlatGeometry's bottom anchor, including left/right asymmetry.
    """
    import mujoco
    from scipy.spatial.transform import Rotation

    from research_a.robots.g1 import FEET_NAMES

    feet = []
    for name in FEET_NAMES:
        site = model.site(name)
        ids = np.flatnonzero(
            (model.geom_bodyid == site.bodyid[0])
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)
            & (model.geom_contype != 0)
        )
        ids = ids[np.argsort(model.geom_pos[ids, 1])]
        if len(ids) != 7:
            raise ValueError("Expected seven G1 collision capsules per foot")
        anchor = site.pos.copy()
        anchor[2] = (
            model.geom(name + "1_collision").pos[2]
            - model.geom(name + "1_collision").size[0]
        )
        points = []
        for i in ids[[0, 1, 3, 5, 6]]:
            r, half = model.geom_size[i, :2]
            axis = Rotation.from_quat(
                model.geom_quat[i], scalar_first=True
            ).as_matrix()[:, 2]
            if abs(axis[2]) > 1e-5:
                raise ValueError("Expected horizontal foot capsules")
            for z in (-r, 0.0):
                for s in np.linspace(-half, half, 10):
                    points.append(model.geom_pos[i] + axis * s + [0.0, 0.0, z] - anchor)
        feet.append(points)
    return np.asarray(feet)


def world_points(geo, state, local):
    center, rotation = geo.feet(state)
    return center.unsqueeze(-2) + local @ rotation.mT
