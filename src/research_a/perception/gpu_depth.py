"""Batched terrain ranges and compact GPU-resident organized depth surfaces."""

import numpy as np
import torch
import warp as wp

from research_a.simulation.sensors import HEIGHT, MOUNT, WIDTH, camera_rays

assert WIDTH <= 256 and HEIGHT <= 128  # Packed bounds use four bytes per cell.
PIXELS = WIDTH * HEIGHT
W = wp.constant(WIDTH)
H = wp.constant(HEIGHT)
MOUNT_WP = wp.constant(wp.vec3(*MOUNT))
COS = wp.constant(float(np.cos(np.deg2rad(47))))
SIN = wp.constant(float(np.sin(np.deg2rad(47))))
FOCAL = wp.constant(float(HEIGHT / (2 * np.tan(np.deg2rad(28)))))


@wp.struct
class Frames:
    depth: wp.array3d(dtype=float)
    positions: wp.array(dtype=wp.vec3)
    rotations: wp.array(dtype=wp.mat33)
    flags: wp.array3d(dtype=wp.uint8)
    bins: int
    bounds: wp.array2d(dtype=wp.int32)


@wp.func
def horizontal(v: wp.vec3, r: wp.mat33):
    f = wp.normalize(wp.vec2(r[0, 0], r[1, 0]))
    return wp.vec3(f[0] * v[0] + f[1] * v[1], -f[1] * v[0] + f[0] * v[1], v[2])


@wp.func
def unproject(ray: wp.vec3, distance: float, r: wp.mat33):
    return horizontal(r @ (MOUNT_WP + ray * distance), r)


@wp.func
def near_window(origin: wp.vec3, direction: wp.vec3, bounds: wp.vec4):
    # A candidate triangle spans <=22 cm. Its supporting neighbour can
    # extend another 22 cm. Leave room for the opposite pixel and the
    # four-pixel free-space stencil (< 8 cm angular separation at 4 m).
    lo = float(0.0)
    hi = float(4.2)
    for axis in range(2):
        a = bounds[axis] - 0.60 - origin[axis]
        b = bounds[axis+2] + 0.60 - origin[axis]
        d = direction[axis]
        if wp.abs(d) < 1.e-8:
            if a > 0.0 or b < 0.0:
                return False
        else:
            lo = wp.max(lo, wp.min(a/d, b/d))
            hi = wp.min(hi, wp.max(a/d, b/d))
    return lo <= hi


@wp.kernel
def render(
    mesh: wp.uint64,
    rays: wp.array2d(dtype=wp.vec3),
    slots: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.bool),
    frames: Frames,
    points: wp.array2d(dtype=wp.vec3),
    support: wp.array2d(dtype=wp.int32),
    roi: wp.array(dtype=wp.vec4),
    keys: wp.array2d(dtype=wp.int32),
    shifts: wp.array(dtype=wp.vec3),
    tilts: wp.array(dtype=wp.mat33),
    sigma: float,
):
    row, y, x = wp.tid()
    if not active[row]:
        return
    # Only exposed cameras reach mark_support. Initialize their pixels here,
    # including rejected ROI rays, instead of clearing the full graph batch.
    support[row, y * W + x] = 0
    slot = slots[row]
    r = frames.rotations[slot]
    origin = frames.positions[slot] + r @ MOUNT_WP
    ray = rays[y, x]
    direction = r @ ray
    if keys.shape[0] > 0:
        if keys.shape[1] == 3:
            mask = keys[row, 2]
            if mask == 0 or (mask == 1 and x < W//2) or (mask == 2 and x >= W//2) or (mask == 3 and y >= H//2):
                frames.depth[slot, y, x] = float(wp.NAN)
                points[row, y * W + x] = wp.vec3(0.0, 0.0, float(wp.NAN))
                return
        robot = keys[row, 0]
        origin = origin + r @ shifts[robot]
        direction = r @ (tilts[robot] @ ray)
    if roi.shape[0] > 0:
        if not near_window(origin, direction, roi[row]):
            frames.depth[slot, y, x] = float(wp.NAN)
            points[row, y * W + x] = wp.vec3(0.0, 0.0, float(wp.NAN))
            return
    hit = wp.mesh_query_ray(mesh, origin, direction, 4.0)
    depth = float(wp.NAN)
    point = wp.vec3(0.0, 0.0, float(wp.NAN))
    if hit.result and hit.t > 0.05 and hit.t < 4.0:
        depth = hit.t
        if keys.shape[0] > 0:
            rng = wp.rand_init(keys[row, 1], y * W + x)
            depth = wp.clamp(depth + sigma * wp.randn(rng), 0.05, 4.0)
        # The reconstruction uses nominal calibration, not privileged true rays.
        p = unproject(ray, depth, r)
        if p[0] >= 0.0 and p[0] < 3.0 and wp.abs(p[1]) < 1.5:
            point = p
    frames.depth[slot, y, x] = depth
    points[row, y * W + x] = point


@wp.func
def triangle(a: wp.vec3, b: wp.vec3, c: wp.vec3, opposite: wp.vec3):
    normal = wp.cross(b - a, c - a)
    flat = wp.isfinite(opposite[2]) and wp.abs(
        wp.dot(opposite - a, normal)
    ) <= 0.003 * wp.length(normal)
    top = -normal[2] * 1.4281480067 > wp.length(wp.vec2(normal[0], normal[1]))
    span = wp.max(wp.length_sq(a - b), wp.max(wp.length_sq(b - c), wp.length_sq(c - a)))
    return top, flat, span


@wp.kernel
def mark_support(
    points: wp.array2d(dtype=wp.vec3),
    support: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.bool),
    bounds: wp.array3d(dtype=wp.int32),
):
    row, y, x, side = wp.tid()
    if not active[row]:
        return
    # Independent writes: one thread per cell, completed before index_triangles.
    linear = (y * (W - 1) + x) * 2 + side
    for cell in range(linear, bounds.shape[1], (W - 1) * (H - 1) * 2):
        bounds[row, cell, 0] = 255
        bounds[row, cell, 1] = 255
        bounds[row, cell, 2] = 0
        bounds[row, cell, 3] = 0
    a = y * W + x
    c = a + W + 1
    b = wp.where(side == 0, a + 1, c)
    d = wp.where(side == 0, c, a + W)
    opposite = wp.where(side == 0, a + W, a + 1)
    top, flat, span = triangle(
        points[row, a], points[row, b], points[row, d], points[row, opposite]
    )
    if top and flat and span <= 0.22 * 0.22:
        wp.atomic_max(support, row, a, 1)
        wp.atomic_max(support, row, b, 1)
        wp.atomic_max(support, row, d, 1)


@wp.kernel
def pack_bounds(
    slots: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.bool),
    bounds: wp.array3d(dtype=wp.int32),
    frames: Frames,
):
    # The atomic reductions need int32 only during construction. An empty
    # cell has ymin=255 > ymax=0. The high byte (ymax) never sets the sign bit.
    row, cell = wp.tid()
    if active[row]:
        frames.bounds[slots[row], cell] = (
            bounds[row, cell, 0] | (bounds[row, cell, 1] << 8)
            | (bounds[row, cell, 2] << 16) | (bounds[row, cell, 3] << 24)
        )


@wp.func
def bin_coord(x: float, bins: int):
    return wp.clamp(int(wp.floor(x * (float(bins) / 3.0))), 0, bins - 1)


@wp.kernel
def index_triangles(
    slots: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.bool),
    points: wp.array2d(dtype=wp.vec3),
    support: wp.array2d(dtype=wp.int32),
    bounds: wp.array3d(dtype=wp.int32),
    frames: Frames,
):
    row, y, x = wp.tid()
    if not active[row]:
        return
    slot = slots[row]
    a = y * W + x
    mask = int(0)
    for side in range(2):
        c = a + W + 1
        b = wp.where(side == 0, a + 1, c)
        d = wp.where(side == 0, c, a + W)
        opp = wp.where(side == 0, a + W, a + 1)
        p = wp.vec3(points[row, a])
        q = wp.vec3(points[row, b])
        r = wp.vec3(points[row, d])
        top, flat, span = triangle(p, q, r, points[row, opp])
        if (
            top
            and support[row, a] != 0
            and support[row, b] != 0
            and support[row, d] != 0
        ):
            if span <= 0.075 * 0.075 or (flat and span <= 0.22 * 0.22):
                mask = mask | (1 << side)
                x0 = bin_coord(wp.min(p[0], wp.min(q[0], r[0])), frames.bins)
                x1 = bin_coord(wp.max(p[0], wp.max(q[0], r[0])), frames.bins)
                y0 = bin_coord(wp.min(p[1], wp.min(q[1], r[1])) + 1.5, frames.bins)
                y1 = bin_coord(wp.max(p[1], wp.max(q[1], r[1])) + 1.5, frames.bins)
                for i in range(x0, x1 + 1):
                    for j in range(y0, y1 + 1):
                        cell = i * frames.bins + j
                        wp.atomic_min(bounds, row, cell, 0, x)
                        wp.atomic_min(bounds, row, cell, 1, y)
                        wp.atomic_max(bounds, row, cell, 2, x)
                        wp.atomic_max(bounds, row, cell, 3, y)
    frames.flags[slot, y, x] = wp.uint8(mask)


@wp.func
def ray_point(frames: Frames, rays: wp.array2d(dtype=wp.vec3), slot: int, index: int):
    y, x = index // W, index % W
    return unproject(rays[y, x], frames.depth[slot, y, x], frames.rotations[slot])


@wp.func
def xy_cross(a: wp.vec3, b: wp.vec3):
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def surface(frames: Frames, rays: wp.array2d(dtype=wp.vec3), slot: int, xy: wp.vec2):
    position = frames.positions[slot]
    rotation = frames.rotations[slot]
    query = horizontal(wp.vec3(xy[0] - position[0], xy[1] - position[1], 0.0), rotation)
    if query[0] < 0.0 or query[0] >= 3.0 or wp.abs(query[1]) >= 1.5:
        return float(wp.NAN)
    cell = bin_coord(query[0], frames.bins) * frames.bins + bin_coord(query[1] + 1.5, frames.bins)
    bounds = frames.bounds[slot, cell]
    best = float(-1.0e10)
    allowed = bool(False)
    for y in range((bounds >> 8) & 255, (bounds >> 24) + 1):
        for x in range(bounds & 255, ((bounds >> 16) & 255) + 1):
            mask = int(frames.flags[slot, y, x])
            if mask == 0:
                continue
            i = y * W + x
            a = ray_point(frames, rays, slot, i)
            # Both triangles share this diagonal. Preserve vertex order and
            # traversal order so ties still select the same surface.
            diagonal = ray_point(frames, rays, slot, i + W + 1)
            for side in range(2):
                if (mask & (1 << side)) != 0:
                    third = ray_point(frames, rays, slot, wp.where(side == 0, i + 1, i + W))
                    b = wp.where(side == 0, third, diagonal)
                    c = wp.where(side == 0, diagonal, third)
                    ab, ac, offset = b - a, c - a, query - a
                    det = xy_cross(ab, ac)
                    if wp.abs(det) > 1.0e-12:
                        u = xy_cross(offset, ac) / det
                        v = xy_cross(ab, offset) / det
                        if u >= -1.0e-6 and v >= -1.0e-6 and u + v <= 1.0 + 1.0e-6:
                            p = a + u * ab + v * ac
                            if p[2] > best:
                                best = p[2]
                                span = wp.max(
                                    wp.length_sq(ab),
                                    wp.max(wp.length_sq(ac), wp.length_sq(c - b)),
                                )
                                nearest = wp.min(
                                    wp.length_sq(p - a),
                                    wp.min(wp.length_sq(p - b), wp.length_sq(p - c)),
                                )
                                allowed = (
                                    span <= 0.05 * 0.05 or nearest <= 0.012 * 0.012
                                )
    if allowed:
        return best + position[2]
    return float(wp.NAN)


@wp.func
def free_space(frames: Frames, slot: int, xyz: wp.vec3):
    r = frames.rotations[slot]
    offset = xyz - frames.positions[slot] - r @ MOUNT_WP
    local = wp.transpose(r) @ offset
    forward = COS * local[0] - SIN * local[2]
    if forward <= 0.05:
        return False
    u = int(wp.floor(float(W) / 2.0 - 0.5 - FOCAL * local[1] / forward))
    v = int(
        wp.floor(
            float(H) / 2.0 - 0.5 - FOCAL * (SIN * local[0] + COS * local[2]) / forward
        )
    )
    if u < 0 or v < 0 or u >= W - 1 or v >= H - 1:
        return False
    expected = wp.length(offset)
    behind = int(0)
    for dy in range(2):
        for dx in range(2):
            measured = frames.depth[slot, v + dy, u + dx]
            if measured < expected - 0.05:
                return False
            if measured > expected + 0.05:
                behind += 1
    return behind >= 3


@wp.kernel
def query_frames(
    frames: Frames,
    rays: wp.array2d(dtype=wp.vec3),
    refs: wp.array2d(dtype=wp.int32),
    xy: wp.array2d(dtype=wp.vec2),
    height: wp.array2d(dtype=float),
    source: wp.array2d(dtype=wp.int32),
    report_veto: int,
):
    row, col = wp.tid()
    point = xy[row, col]
    height[row, col] = float(wp.NAN)
    source[row, col] = -1
    for i in range(refs.shape[1]):
        slot = refs[row, i]
        if slot < 0:
            break
        z = surface(frames, rays, slot, point)
        if wp.isfinite(z):
            for prior in range(0, i, 3):
                if free_space(frames, refs[row, prior], wp.vec3(point[0], point[1], z)):
                    if report_veto != 0:
                        source[row, col] = -2
                    return
            height[row, col] = z
            source[row, col] = i
            return


def terrain_ray_mesh(atlas, device):
    """One static triangle mesh shared by all camera poses in the atlas."""
    vertices, faces = [], []
    count = 0
    for (parts, _), origin in zip(atlas.tiles, atlas.origins, strict=True):
        for part in parts:
            mesh = part.mesh()
            vertices.append(mesh.vertices + origin)
            faces.append(mesh.faces + count)
            count += len(mesh.vertices)
    return wp.Mesh(
        wp.array(
            np.concatenate(vertices).astype(np.float32),
            dtype=wp.vec3,
            device=str(device),
        ),
        wp.array(
            np.concatenate(faces).astype(np.int32).ravel(),
            dtype=wp.int32,
            device=str(device),
        ),
    )


class GpuDepthSurfaces:
    def __init__(self, atlas, slots, device, *, bins=12):
        if not isinstance(bins, int) or not 1 <= bins <= 128:
            raise ValueError("Expected 1 to 128 spatial bins per axis")
        self.cells = bins * bins
        self.device = torch.device(device)
        self.mesh = terrain_ray_mesh(atlas, device)
        self.rays = wp.array(
            camera_rays().astype(np.float32), dtype=wp.vec3, ndim=2, device=str(device)
        )
        self.full = wp.empty(0, dtype=wp.vec4, device=str(device))
        self.empty_keys = wp.empty((0, 2), dtype=wp.int32, device=str(device))
        self.shifts = wp.empty(0, dtype=wp.vec3, device=str(device))
        self.tilts = wp.empty(0, dtype=wp.mat33, device=str(device))
        self.sigma = 0.0
        self.frames = Frames()
        self.frames.bins = bins
        self.frames.depth = wp.empty(
            (slots, HEIGHT, WIDTH), dtype=wp.float32, device=str(device)
        )
        self.frames.positions = wp.empty(slots, dtype=wp.vec3, device=str(device))
        self.frames.rotations = wp.empty(slots, dtype=wp.mat33, device=str(device))
        self.frames.flags = wp.empty(
            (slots, HEIGHT - 1, WIDTH - 1), dtype=wp.uint8, device=str(device)
        )
        self.frames.bounds = wp.empty(
            (slots, self.cells), dtype=wp.int32, device=str(device)
        )

    def set_noise(self, shifts, tilts, sigma):
        self.shifts = wp.from_torch(shifts, dtype=wp.vec3)
        self.tilts = wp.from_torch(tilts, dtype=wp.mat33)
        self.sigma = sigma

    def stream(self):
        return wp.ScopedStream(
            wp.stream_from_torch(torch.cuda.current_stream(self.device)),
            sync_enter=False,
        )

    @torch.no_grad()
    def write(self, slots, positions, rotations, *, keys=None):
        # Chunk physical exposures to bound temporary storage.
        offset = 0
        for refs, xyz, rot in zip(
            slots.split(512), positions.split(512), rotations.split(512), strict=True
        ):
            chunk = None if keys is None else keys[offset:offset+len(refs)]
            self.write_masked(refs, xyz, rot, torch.ones_like(refs, dtype=torch.bool), keys=chunk)
            offset += len(refs)

    @torch.no_grad()
    def write_masked(self, slots, positions, rotations, active, *, roi=None, keys=None):
        count = len(slots)
        if count == 0:
            return
        positions_buffer = wp.to_torch(self.frames.positions)
        rotations_buffer = wp.to_torch(self.frames.rotations)
        positions_buffer[slots] = torch.where(
            active[:, None], positions, positions_buffer[slots]
        )
        rotations_buffer[slots] = torch.where(
            active[:, None, None], rotations, rotations_buffer[slots]
        )
        points = torch.empty((count, PIXELS, 3), device=self.device)
        support = torch.empty((count, PIXELS), dtype=torch.int32, device=self.device)
        scratch = torch.empty((count, self.cells, 4), dtype=torch.int32, device=self.device)
        bounds = wp.from_torch(scratch, dtype=wp.int32)
        refs = wp.from_torch(slots, dtype=wp.int32)
        enabled = wp.from_torch(active, dtype=wp.bool)
        xyz = wp.from_torch(points, dtype=wp.vec3)
        flags = wp.from_torch(support, dtype=wp.int32)
        with self.stream():
            wp.launch(
                render,
                (count, HEIGHT, WIDTH),
                [self.mesh.id, self.rays, refs, enabled, self.frames, xyz, flags,
                 self.full if roi is None else wp.from_torch(roi, dtype=wp.vec4),
                 self.empty_keys if keys is None else wp.from_torch(keys, dtype=wp.int32),
                 self.shifts, self.tilts, self.sigma],
                device=str(self.device),
            )
            wp.launch(
                mark_support,
                (count, HEIGHT - 1, WIDTH - 1, 2),
                [xyz, flags, enabled, bounds],
                device=str(self.device),
            )
            wp.launch(
                index_triangles,
                (count, HEIGHT - 1, WIDTH - 1),
                [refs, enabled, xyz, flags, bounds, self.frames],
                device=str(self.device),
            )
            wp.launch(
                pack_bounds,
                (count, self.cells),
                [refs, enabled, bounds, self.frames],
                device=str(self.device),
            )

    @torch.no_grad()
    def read(self, refs, xy, *, report_veto=False):
        height = torch.empty(xy.shape[:2], device=self.device)
        source = torch.empty_like(height, dtype=torch.int32)
        with self.stream():
            wp.launch(
                query_frames,
                height.shape,
                [
                    self.frames,
                    self.rays,
                    wp.from_torch(refs, dtype=wp.int32),
                    wp.from_torch(xy, dtype=wp.vec2),
                    wp.from_torch(height),
                    wp.from_torch(source),
                    int(report_veto),
                ],
                device=str(self.device),
            )
        return height, source
