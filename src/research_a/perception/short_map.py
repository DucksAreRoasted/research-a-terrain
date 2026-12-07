"""Causal frontal height map from surfaces directly observed in organized depth frames."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import warp as wp

from research_a.perception.memory import MAX_AGE
from research_a.simulation.sensors import MOUNT


@wp.kernel
def _sample_frames(
    meshes: wp.array(dtype=wp.uint64),
    xy: wp.array(dtype=wp.vec2),
    ceiling: float,
    extent: float,
    heights: wp.array(dtype=float),
    source: wp.array(dtype=int),
):
    i = wp.tid()
    p = wp.vec3(xy[i][0], xy[i][1], ceiling)
    for j in range(meshes.shape[0]):
        hit = wp.mesh_query_ray(meshes[j], p, wp.vec3(0.0, 0.0, -1.0), extent)
        if hit.result:
            # A grazing-angle pixel can span a whole trench. On sparse triangles,
            # interpolate only near a measured vertex, even when all four pixels agree.
            a = wp.mesh_eval_position(meshes[j], hit.face, 1.0, 0.0)
            b = wp.mesh_eval_position(meshes[j], hit.face, 0.0, 1.0)
            c = wp.mesh_eval_position(meshes[j], hit.face, 0.0, 0.0)
            largest = wp.max(
                wp.length_sq(a - b), wp.max(wp.length_sq(b - c), wp.length_sq(c - a))
            )
            if largest > 0.105 * 0.105:
                q = wp.vec3(p[0], p[1], ceiling - hit.t)
                nearest = wp.min(
                    wp.length_sq(q - a),
                    wp.min(wp.length_sq(q - b), wp.length_sq(q - c)),
                )
                if nearest > 0.016 * 0.016:
                    continue
            heights[i] = ceiling - hit.t
            source[i] = j
            break


@lru_cache(maxsize=8)
def _image_faces(height, width):
    grid = np.arange(height * width, dtype=np.int32).reshape(height, width)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    return np.concatenate(
        (
            np.stack((a, b, d), axis=-1).reshape(-1, 3),
            np.stack((a, d, c), axis=-1).reshape(-1, 3),
        )
    )


def organized_points(rays, ranges, mount):
    valid = (ranges > 0.05) & (ranges < 4.0)
    return mount + rays * np.where(valid, ranges, np.nan)[..., None]


def _contradicted(xyz, view):
    """Actual range returns behind a proposed surface provide free-space evidence."""
    origin, rotation, depth = view
    x, y, z = ((xyz - origin) @ rotation).T
    c, s = np.cos(np.deg2rad(47)), np.sin(np.deg2rad(47))
    forward = c * x - s * z
    h, w = depth.shape
    f = h / (2 * np.tan(np.deg2rad(28)))
    safe = np.maximum(0.05, forward)
    u = np.floor(w / 2 - 0.5 - f * y / safe).astype(int)
    v = np.floor(h / 2 - 0.5 - f * (s * x + c * z) / safe).astype(int)
    inside = (forward > 0.05) & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
    u = u.clip(0, w - 2)
    v = v.clip(0, h - 2)
    measured = np.stack([depth[v + dv, u + du] for dv in (0, 1) for du in (0, 1)])
    expected = np.linalg.norm(xyz - origin, axis=1)
    behind = measured > expected + 0.05
    return (
        inside & (behind.sum(axis=0) >= 3) & ~(measured < expected - 0.05).any(axis=0)
    )


@dataclass
class HeightLayers:
    """Heights are in the map world frame. Distances use metres, ages use seconds or ticks."""

    height: np.ndarray
    valid: np.ndarray
    uncertainty_m: np.ndarray
    age_s: np.ndarray
    age_steps: np.ndarray


def height_uncertainty(height, temporal_delta=None):
    """Observed vertical variation over one grid pitch and, if available, across views.

    NaN means no evidence for a height spread, including an isolated single hit.
    A zero spread is agreement among the available measurements.
    """
    spread = (
        np.full(height.shape, np.nan, dtype=np.float32)
        if temporal_delta is None
        else np.asarray(temporal_delta, dtype=np.float32).copy()
    )
    for axis in (-2, -1):
        h = height.swapaxes(0, axis)
        out = spread.swapaxes(0, axis)
        jump = np.abs(h[1:] - h[:-1])
        np.fmax(out[1:], jump, out=out[1:])
        np.fmax(out[:-1], jump, out=out[:-1])
    spread[~np.isfinite(height)] = np.nan
    return spread


class ShortTerrainMap:
    def __init__(self, max_age_steps):
        self.max_age_steps = max_age_steps
        self.frames = deque()
        self.z_offset = 0.0
        self.views = deque()
        self.last_step = None

    def sample_frame(self, local, position, rotation, basis, xy, t, step):
        self._ingest(local, position, rotation, basis, t, step)
        height, age, _ = self._observed(xy, t)
        return height, age

    def sample_layers(self, local, position, rotation, basis, xy, t, step):
        """Ingest one depth frame and query all layers on the 2-D frontal grid."""
        self._ingest(local, position, rotation, basis, t, step)
        return self.query_layers(xy)

    def query_layers(self, xy):
        """Read XY grids at the latest depth timestamp without writing a frame."""
        if xy.ndim < 3 or xy.shape[-1] != 2:
            raise ValueError(
                "Expected XY grids with shape (..., nx, ny, 2)"
            )
        if not self.views:
            raise ValueError("Ingest a depth frame before querying the terrain")
        t, step = self.views[-1][1], self.last_step
        height, age, source_steps = self._observed(xy, t)
        valid = np.isfinite(height)
        ticks = np.full(height.shape, -1, dtype=np.int32)
        if step is not None:
            known = valid & (source_steps >= 0)
            ticks[known] = step - source_steps[known]
        # Compare distinct timestamps. One observation alone cannot estimate temporal spread.
        temporal = np.full(height.shape, np.nan, dtype=np.float32)
        if len(self.frames) > 1 and valid.any():
            older, older_age, _ = self._sample(xy[valid], t, oldest_first=True)
            temporal[valid] = np.where(
                older_age > age[valid], abs(older - height[valid]), np.nan
            )
        return HeightLayers(
            height, valid, height_uncertainty(height, temporal), age, ticks
        )

    def _ingest(self, local, position, rotation, basis, t, step):
        cutoff = (
            t - MAX_AGE if self.max_age_steps is None else step - self.max_age_steps
        )
        stamp = t if self.max_age_steps is None else step
        while self.frames and self.frames[0][0] < cutoff:
            self.frames.popleft()
        while self.views and self.views[0][0] < cutoff:
            self.views.popleft()
        world = local @ rotation.T + position[:3]
        planar = (world[..., :2] - position[:2]) @ basis.T
        valid = (
            (planar[..., 0] >= 0)
            & (planar[..., 0] < 3)
            & (abs(planar[..., 1]) < 1.5)
            & np.isfinite(world).all(axis=-1)
        )
        vertices = world.reshape(-1, 3)
        faces = _image_faces(*local.shape[:2])
        faces = faces[valid.ravel()[faces].all(axis=1)]
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        ab, ac = b - a, c - a
        normal = np.cross(ab, ac)
        length2 = np.maximum.reduce(
            [np.einsum("ij,ij->i", v, v) for v in (ab, ac, c - b)]
        )
        # Neighboring image rays may be far apart at shallow viewing angles. Extend
        # their span only when the opposite pixel also lies on the same plane.
        # Both configured triangle windings point down on surfaces seen from above.
        opposite = faces[:, 0] + faces[:, 2] - faces[:, 1]
        # Second triangle is (a,d,c), so the missing b is a+d-c.
        first = faces[:, 1] - faces[:, 0] == 1
        opposite = np.where(first, opposite, faces[:, 0] + faces[:, 1] - faces[:, 2])
        plane_error = abs(np.einsum("ij,ij->i", vertices[opposite] - a, normal))
        flat_quad = valid.ravel()[opposite] & (
            plane_error <= 0.003 * np.linalg.norm(normal, axis=1)
        )
        top = -normal[:, 2] * np.tan(np.deg2rad(55)) > np.linalg.norm(
            normal[:, :2], axis=1
        )
        # Reject isolated wall-to-top triangles: each of the three vertices must
        # have an adjacent near-coplanar depth quad of its own on a nonvertical face.
        supported = np.zeros(len(vertices), dtype=bool)
        supported[faces[top & flat_quad & (length2 <= 0.22**2)].ravel()] = True
        local_surface = supported[faces].all(axis=1)
        faces = faces[
            top
            & local_surface
            & ((length2 <= 0.075**2) | (flat_quad & (length2 <= 0.22**2)))
        ]
        if len(faces):
            # Register only the vertical datum of this map. Match overlapping measured
            # surfaces, robustly rejecting steps, occlusions and non-overlapping frames.
            if self.frames:
                sample = vertices[faces[:: max(1, len(faces) // 320)]].mean(axis=1)
                ref, _, _ = self._sample(sample[:, :2], t, oldest_first=True)
                delta = ref - sample[:, 2]
                valid_delta = delta[np.isfinite(delta)]
                if len(valid_delta) >= 24:
                    center = np.median(valid_delta)
                    if (
                        np.median(abs(valid_delta - center)) <= 0.018
                        and abs(center - self.z_offset) <= 0.07
                    ):
                        self.z_offset = float(center)
            vertices[:, 2] += self.z_offset
            points = wp.array(
                np.nan_to_num(vertices).astype("f"), dtype=wp.vec3, device="cpu"
            )
            indices = wp.array(faces.ravel(), dtype=wp.int32, device="cpu")
            mesh = wp.Mesh(points, indices)
            z = vertices[valid.ravel(), 2]
            self.frames.append((stamp, t, mesh, z.min(), z.max(), step))
        origin = position[:3] + rotation @ MOUNT + [0, 0, self.z_offset]
        self.views.append(
            (stamp, t, (origin, rotation, np.linalg.norm(local - MOUNT, axis=2)))
        )
        self.last_step = step

    def _observed(self, xy, t):
        height, age, source_steps = self._sample(xy, t)
        flat_h = height.reshape(-1)
        idx = np.flatnonzero(np.isfinite(flat_h))
        points = np.column_stack((xy.reshape(-1, 2)[idx], flat_h[idx]))
        conflict = np.zeros(len(idx), bool)
        for _, view_t, view in list(self.views)[::-3]:
            older = (t - age.ravel()[idx]) < view_t - 1e-6
            active = np.flatnonzero(older & ~conflict)
            if len(active):
                conflict[active] |= _contradicted(points[active], view)
        height.ravel()[idx[conflict]] = np.nan
        age.ravel()[idx[conflict]] = np.nan
        return height, age, source_steps

    def _sample(self, xy, t, oldest_first=False):
        shape = xy.shape[:-1]
        height = np.full(np.prod(shape), np.nan, np.float32)
        age = np.full(len(height), np.nan)
        source_steps = np.full(len(height), -1, dtype=np.int64)
        if self.frames:
            frames = list(self.frames) if oldest_first else list(reversed(self.frames))
            upper = max(frame[4] for frame in frames) + 0.25
            lower = min(frame[3] for frame in frames) - 0.25
            meshes = wp.array([f[2].id for f in frames], dtype=wp.uint64, device="cpu")
            queries = wp.array(
                xy.reshape(-1, 2).astype("f"), dtype=wp.vec2, device="cpu"
            )
            heights = wp.array(height, dtype=wp.float32, device="cpu")
            source = wp.full(len(height), -1, dtype=wp.int32, device="cpu")
            wp.launch(
                _sample_frames,
                len(height),
                inputs=[meshes, queries, upper, upper - lower, heights, source],
                device="cpu",
            )
            height = heights.numpy()
            idx = source.numpy()
            hit = idx >= 0
            source_steps[hit] = np.array(
                [f[5] if f[5] is not None else -1 for f in frames], dtype=np.int64
            )[idx[hit]]
            age[hit] = t - np.array([f[1] for f in frames])[idx[hit]]
        return height.reshape(shape), age.reshape(shape), source_steps.reshape(shape)
