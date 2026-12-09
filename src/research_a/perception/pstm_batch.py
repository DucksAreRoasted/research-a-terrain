"""Device-resident batched lookup of prepared depth meshes."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from research_a.perception.short_map import HeightLayers, mesh_surface
from research_a.robots.g1 import SIM_DT

PITCH_COS = wp.constant(float(np.cos(np.deg2rad(47.0))))
PITCH_SIN = wp.constant(float(np.sin(np.deg2rad(47.0))))
FOCAL_PER_ROW = wp.constant(float(1.0 / (2.0 * np.tan(np.deg2rad(28.0)))))


@wp.struct
class _Frames:
    meshes: wp.array(dtype=wp.uint64)
    timestamps: wp.array(dtype=int)
    origins: wp.array(dtype=wp.vec3)
    rotations: wp.array(dtype=wp.mat33)
    depth: wp.array3d(dtype=float)


@wp.func
def _free_space(frames: _Frames, frame: int, xyz: wp.vec3):
    local = wp.transpose(frames.rotations[frame]) @ (xyz - frames.origins[frame])
    forward = PITCH_COS * local[0] - PITCH_SIN * local[2]
    if forward <= 0.05:
        return False
    rows, cols = frames.depth.shape[1], frames.depth.shape[2]
    focal = float(rows) * FOCAL_PER_ROW
    u = int(wp.floor(float(cols) / 2.0 - 0.5 - focal * local[1] / forward))
    v = int(
        wp.floor(
            float(rows) / 2.0
            - 0.5
            - focal * (PITCH_SIN * local[0] + PITCH_COS * local[2]) / forward
        )
    )
    if u < 0 or v < 0 or u >= cols - 1 or v >= rows - 1:
        return False
    expected = wp.length(xyz - frames.origins[frame])
    behind = wp.int32(0)
    for dv in range(2):
        for du in range(2):
            distance = frames.depth[frame, v + dv, u + du]
            if distance < expected - 0.05:
                return False
            if distance > expected + 0.05:
                behind += 1
    return behind >= 3


@wp.kernel
def _query(
    frames: _Frames,
    frame_ids: wp.array2d(dtype=int),
    sizes: wp.array(dtype=int),
    bounds: wp.array(dtype=wp.vec2),
    now: wp.array(dtype=int),
    coords: wp.array2d(dtype=wp.vec2),
    span_sq: float,
    radius_sq: float,
    height: wp.array2d(dtype=float),
    age: wp.array2d(dtype=int),
    temporal: wp.array2d(dtype=float),
):
    row, col = wp.tid()
    xy = coords[row, col]
    z_range = bounds[row]
    p = wp.vec3(xy[0], xy[1], z_range[0])
    selected = wp.int32(-1)
    z = float(wp.NAN)
    n = sizes[row]
    for slot in range(n - 1, -1, -1):
        idx = frame_ids[row, slot]
        if frames.meshes[idx] != wp.uint64(0):
            hit = mesh_surface(frames.meshes[idx], p, z_range[1], span_sq, radius_sq)
            if hit[1] > 0.0:
                z = hit[0]
                selected = idx
                break

    age[row, col] = -1
    height[row, col] = wp.NAN
    temporal[row, col] = wp.NAN
    if selected < 0:
        return
    stamp = frames.timestamps[selected]
    for slot in range(n - 1, -1, -3):
        idx = frame_ids[row, slot]
        if frames.timestamps[idx] > stamp and _free_space(
            frames, idx, wp.vec3(xy[0], xy[1], z)
        ):
            return
    age[row, col] = now[row] - stamp
    height[row, col] = z

    for slot in range(n):
        idx = frame_ids[row, slot]
        if frames.timestamps[idx] >= stamp:
            break
        if frames.meshes[idx] != wp.uint64(0):
            hit = mesh_surface(frames.meshes[idx], p, z_range[1], span_sq, radius_sq)
            if hit[1] > 0.0:
                temporal[row, col] = wp.abs(z - hit[0])
                break


@wp.kernel
def _uncertainty(
    height: wp.array2d(dtype=float),
    temporal: wp.array2d(dtype=float),
    nx: int,
    ny: int,
    uncertainty: wp.array2d(dtype=float),
):
    row, col = wp.tid()
    z = height[row, col]
    val = wp.float32(-1.0)
    if wp.isfinite(z):
        if wp.isfinite(temporal[row, col]):
            val = temporal[row, col]
        x, y = col // ny, col % ny
        for delta in range(-1, 2, 2):
            if x + delta >= 0 and x + delta < nx:
                other = height[row, col + delta * ny]
                if wp.isfinite(other):
                    val = wp.max(val, wp.abs(other - z))
            if y + delta >= 0 and y + delta < ny:
                other = height[row, col + delta]
                if wp.isfinite(other):
                    val = wp.max(val, wp.abs(other - z))
    uncertainty[row, col] = val if val >= 0.0 else wp.NAN


@dataclass(frozen=True, slots=True)
class PreparedDepth:
    """One organized capture and an optional terrain mesh in world coordinates."""

    tick: int
    mesh: wp.Mesh | None
    low: float
    high: float
    origin: np.ndarray
    rotation: np.ndarray
    depth: np.ndarray


def prepared_depth(mapper):
    """Pair the meshes and raw views retained by a fixed-datum ShortTerrainMap."""
    if len({view[0] for view in mapper.views}) != len(mapper.views):
        raise ValueError("Prepare captures with repeated exposure ticks separately")
    meshes = {f[0]: f[2:5] for f in mapper.frames}
    return [
        PreparedDepth(tick, *meshes.get(tick, (None, np.inf, -np.inf)), *view)
        for tick, _, view in mapper.views
    ]


class DepthBank:
    def __init__(self, records, device):
        self.device = device
        self.records = tuple(records)
        if not self.records:
            raise ValueError("A depth bank requires at least one capture")
        self.frames = _Frames()
        self.frames.meshes = wp.array(
            [r.mesh.id if r.mesh is not None else 0 for r in self.records],
            dtype=wp.uint64,
            device=device,
        )
        self.frames.timestamps = wp.array(
            [r.tick for r in self.records], dtype=int, device=device
        )
        self.frames.origins = wp.array(
            np.stack([r.origin for r in self.records]), dtype=wp.vec3, device=device
        )
        self.frames.rotations = wp.array(
            np.stack([r.rotation for r in self.records]), dtype=wp.mat33, device=device
        )
        self.frames.depth = wp.array(
            np.stack([r.depth for r in self.records]), dtype=wp.float32, device=device
        )

    def queries(self, windows, ticks, xy, *, span=0.05, radius=0.012):
        """Pack ordered causal window IDs and fixed-size query grids."""
        return PreparedQueries(self, windows, ticks, xy, span, radius)


class PreparedQueries:
    def __init__(self, bank, windows, ticks, xy, span, radius):
        if xy.ndim != 4 or xy.shape[-1] != 2 or not len(xy):
            raise ValueError("Expected a nonempty batch of XY grids")
        n, nx, ny, _ = xy.shape
        if len(windows) != n or len(ticks) != n:
            raise ValueError("Expected one depth window and timestamp per query grid")
        if span <= 0 or radius < 0:
            raise ValueError("Invalid triangle span or vertex radius")
        self.grid_shape = (n, nx, ny)
        self.shape = (n, nx * ny)
        self.bank = bank
        self.span, self.radius = span**2, radius**2
        width = max(1, max(map(len, windows)))
        frame_ids = np.full((n, width), -1, dtype=np.int32)
        sizes = np.array([len(window) for window in windows], dtype=np.int32)
        bounds = np.zeros((n, 2), dtype=np.float32)
        for i, (window, tick) in enumerate(zip(windows, ticks, strict=True)):
            if any(idx < 0 or idx >= len(bank.records) for idx in window):
                raise ValueError("Depth frame index outside the bank")
            selected = [bank.records[idx] for idx in window]
            stamps = [r.tick for r in selected]
            if stamps != sorted(stamps) or (stamps and stamps[-1] > tick):
                raise ValueError("Depth window is out of order or reads a future frame")
            frame_ids[i, : len(window)] = window
            meshes = [r for r in selected if r.mesh is not None]
            if meshes:
                hi = max(r.high for r in meshes) + 0.25
                lo = min(r.low for r in meshes) - 0.25
                bounds[i] = hi, hi - lo
        device = bank.device
        self.ids = wp.array(frame_ids, dtype=int, device=device)
        self.sizes = wp.array(sizes, dtype=int, device=device)
        self.bounds = wp.array(bounds, dtype=wp.vec2, device=device)
        self.ticks = wp.array(ticks, dtype=int, device=device)
        self.xy = wp.array(xy.reshape(n, nx * ny, 2), dtype=wp.vec2, device=device)
        self.height = wp.empty(self.shape, dtype=float, device=device)
        self.age = wp.empty(self.shape, dtype=int, device=device)
        self.temporal = wp.empty(self.shape, dtype=float, device=device)
        self.uncertainty = wp.empty(self.shape, dtype=float, device=device)

    def launch(self):
        wp.launch(
            _query,
            dim=self.shape,
            device=self.bank.device,
            inputs=[
                self.bank.frames,
                self.ids,
                self.sizes,
                self.bounds,
                self.ticks,
                self.xy,
                self.span,
                self.radius,
                self.height,
                self.age,
                self.temporal,
            ],
        )
        _, nx, ny = self.grid_shape
        wp.launch(
            _uncertainty,
            dim=self.shape,
            device=self.bank.device,
            inputs=[self.height, self.temporal, nx, ny, self.uncertainty],
        )

    def read(self):
        height = self.height.numpy().reshape(self.grid_shape)
        steps = self.age.numpy().reshape(self.grid_shape)
        valid = steps >= 0
        age = np.where(valid, steps * SIM_DT, np.nan)
        uncertainty = self.uncertainty.numpy().reshape(self.grid_shape)
        return HeightLayers(height, valid, uncertainty, age, steps)
