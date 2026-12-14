"""Causal frontal height map from surfaces directly observed in organized depth frames."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import warp as wp

from research_a.perception.memory import MAX_AGE
from research_a.simulation.sensors import MOUNT


@wp.func
def mesh_surface(
    mesh: wp.uint64,
    p: wp.vec3,
    extent: float,
    triangle_span_squared: float,
    vertex_radius_squared: float,
):
    hit = wp.mesh_query_ray(mesh, p, wp.vec3(0.0, 0.0, -1.0), extent)
    if hit.result:
        a = wp.mesh_eval_position(mesh, hit.face, 1.0, 0.0)
        b = wp.mesh_eval_position(mesh, hit.face, 0.0, 1.0)
        c = wp.mesh_eval_position(mesh, hit.face, 0.0, 0.0)
        largest = wp.max(
            wp.length_sq(a - b), wp.max(wp.length_sq(b - c), wp.length_sq(c - a))
        )
        if largest > triangle_span_squared:
            q = wp.vec3(p[0], p[1], p[2] - hit.t)
            nearest = wp.min(
                wp.length_sq(q - a),
                wp.min(wp.length_sq(q - b), wp.length_sq(q - c)),
            )
            if nearest > vertex_radius_squared:
                return wp.vec2(0.0, 0.0)
        return wp.vec2(p[2] - hit.t, 1.0)
    return wp.vec2(0.0, 0.0)


@wp.kernel
def _sample_frames(
    meshes: wp.array(dtype=wp.uint64),
    xy: wp.array(dtype=wp.vec2),
    ceiling: float,
    extent: float,
    triangle_span_squared: float,
    vertex_radius_squared: float,
    heights: wp.array(dtype=float),
    source: wp.array(dtype=int),
):
    i = wp.tid()
    p = wp.vec3(xy[i][0], xy[i][1], ceiling)
    for j in range(meshes.shape[0]):
        hit = mesh_surface(
            meshes[j], p, extent, triangle_span_squared, vertex_radius_squared
        )
        if hit[1] > 0.0:
            heights[i] = hit[0]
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
    def __init__(self, max_age_steps, *, register_vertical=True, device="cpu"):
        self.max_age_steps = max_age_steps
        self.register_vertical = register_vertical
        self.device = device
        self.frames = deque()
        self.z_offset = 0.0
        self.views = deque()
        self.last_step = None

    def sample_frame(self, local, position, rotation, basis, xy, t, step):
        self.ingest(local, position, rotation, basis, t, step)
        height, age, _ = self._observed(xy, t)
        return height, age

    def sample_layers(self, local, position, rotation, basis, xy, t, step):
        """Ingest one depth frame and query all layers on the 2-D frontal grid."""
        self.ingest(local, position, rotation, basis, t, step)
        return self.query_layers(xy)

    def query_layers(
        self,
        xy,
        *,
        at=None,
        max_age_steps=None,
        max_triangle_span_m=0.105,
        vertex_radius_m=0.016,
    ):
        """Read XY grids at the latest exposure or a specified (time, control step)."""
        if xy.ndim < 3 or xy.shape[-1] != 2:
            raise ValueError("Expected XY grids with shape (..., nx, ny, 2)")
        if at is None:
            if not self.views:
                raise ValueError("Ingest a depth frame before querying the terrain")
            t, step = self.views[-1][1], self.last_step
            frames, views = self.frames, self.views
        else:
            t, step = at
            frames, views = self._history_at(t, step, max_age_steps)
        height, age, source_steps = self._observed(
            xy,
            t,
            frames=frames,
            views=views,
            max_triangle_span_m=max_triangle_span_m,
            vertex_radius_m=vertex_radius_m,
        )
        valid = np.isfinite(height)
        ticks = np.full(height.shape, -1, dtype=np.int32)
        if step is not None:
            known = valid & (source_steps >= 0)
            ticks[known] = step - source_steps[known]
        # Compare distinct timestamps. One observation alone cannot estimate temporal spread.
        temporal = np.full(height.shape, np.nan, dtype=np.float32)
        if len(frames) > 1 and valid.any():
            older, older_age, _ = self._sample(
                xy[valid],
                t,
                oldest_first=True,
                frames=frames,
                max_triangle_span_m=max_triangle_span_m,
                vertex_radius_m=vertex_radius_m,
            )
            temporal[valid] = np.where(
                older_age > age[valid], abs(older - height[valid]), np.nan
            )
        return HeightLayers(
            height, valid, height_uncertainty(height, temporal), age, ticks
        )

    def _history_at(self, t, step, max_age_steps=None):
        if max_age_steps is not None and (
            self.max_age_steps is None or not 0 <= max_age_steps <= self.max_age_steps
        ):
            raise ValueError("Requested history exceeds the retained step window")
        stamp = t if self.max_age_steps is None else step
        max_age = MAX_AGE if self.max_age_steps is None else self.max_age_steps
        if max_age_steps is not None:
            max_age = max_age_steps
        frames = [
            f for f in self.frames if stamp - max_age <= f[0] <= stamp and f[1] <= t
        ]
        views = [
            v for v in self.views if stamp - max_age <= v[0] <= stamp and v[1] <= t
        ]
        return frames, views

    def query_height(
        self,
        xy,
        *,
        at,
        max_age_steps=None,
        max_triangle_span_m=0.105,
        vertex_radius_m=0.016,
    ):
        """Read height and source age without computing the uncertainty layer."""
        if xy.ndim < 2 or xy.shape[-1] != 2:
            raise ValueError("Expected XY points with shape (..., 2)")
        if max_triangle_span_m <= 0 or vertex_radius_m < 0:
            raise ValueError("Invalid triangle span or vertex radius")
        t, step = at
        frames, views = self._history_at(t, step, max_age_steps)
        height, age, _ = self._observed(
            xy,
            t,
            frames=frames,
            views=views,
            max_triangle_span_m=max_triangle_span_m,
            vertex_radius_m=vertex_radius_m,
        )
        return height, age

    def ingest(self, local, position, rotation, basis, t, step):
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
            if self.register_vertical and self.frames:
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
                np.nan_to_num(vertices).astype("f"), dtype=wp.vec3, device=self.device
            )
            indices = wp.array(faces.ravel(), dtype=wp.int32, device=self.device)
            mesh = wp.Mesh(points, indices)
            z = vertices[valid.ravel(), 2]
            self.frames.append((stamp, t, mesh, z.min(), z.max(), step))
        origin = position[:3] + rotation @ MOUNT + [0, 0, self.z_offset]
        self.views.append(
            (stamp, t, (origin, rotation, np.linalg.norm(local - MOUNT, axis=2)))
        )
        self.last_step = step

    def _observed(
        self,
        xy,
        t,
        *,
        frames=None,
        views=None,
        max_triangle_span_m=0.105,
        vertex_radius_m=0.016,
    ):
        height, age, source_steps = self._sample(
            xy,
            t,
            frames=frames,
            max_triangle_span_m=max_triangle_span_m,
            vertex_radius_m=vertex_radius_m,
        )
        flat_h = height.reshape(-1)
        idx = np.flatnonzero(np.isfinite(flat_h))
        points = np.column_stack((xy.reshape(-1, 2)[idx], flat_h[idx]))
        conflict = np.zeros(len(idx), bool)
        for _, view_t, view in list(self.views if views is None else views)[::-3]:
            older = (t - age.ravel()[idx]) < view_t - 1e-6
            active = np.flatnonzero(older & ~conflict)
            if len(active):
                conflict[active] |= _contradicted(points[active], view)
        height.ravel()[idx[conflict]] = np.nan
        age.ravel()[idx[conflict]] = np.nan
        return height, age, source_steps

    def _sample(
        self,
        xy,
        t,
        oldest_first=False,
        *,
        frames=None,
        max_triangle_span_m=0.105,
        vertex_radius_m=0.016,
    ):
        shape = xy.shape[:-1]
        height = np.full(np.prod(shape), np.nan, np.float32)
        age = np.full(len(height), np.nan)
        source_steps = np.full(len(height), -1, dtype=np.int64)
        frames = self.frames if frames is None else frames
        if frames:
            frames = list(frames) if oldest_first else list(reversed(frames))
            upper = max(frame[4] for frame in frames) + 0.25
            lower = min(frame[3] for frame in frames) - 0.25
            meshes = wp.array(
                [f[2].id for f in frames], dtype=wp.uint64, device=self.device
            )
            queries = wp.array(
                xy.reshape(-1, 2).astype("f"), dtype=wp.vec2, device=self.device
            )
            heights = wp.array(height, dtype=wp.float32, device=self.device)
            source = wp.full(len(height), -1, dtype=wp.int32, device=self.device)
            wp.launch(
                _sample_frames,
                len(height),
                inputs=[
                    meshes,
                    queries,
                    upper,
                    upper - lower,
                    max_triangle_span_m**2,
                    vertex_radius_m**2,
                    heights,
                    source,
                ],
                device=self.device,
            )
            height = heights.numpy()
            idx = source.numpy()
            hit = idx >= 0
            source_steps[hit] = np.array(
                [f[5] if f[5] is not None else -1 for f in frames], dtype=np.int64
            )[idx[hit]]
            age[hit] = t - np.array([f[1] for f in frames])[idx[hit]]
        return height.reshape(shape), age.reshape(shape), source_steps.reshape(shape)
