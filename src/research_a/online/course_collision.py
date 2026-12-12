"""Cull impossible static course pairs before MuJoCo Warp's usual pair filter.

Only used while capturing graphs for one immutable course. The original NXN
path remains available for validation and uncaptured execution.
"""

import copy
from unittest.mock import patch

import mujoco
import numpy as np
import warp as wp
from mujoco_warp._src import collision_driver as driver

CELL = 4.0
LANES = 128


def index(model, pairs):
    static = model.geom_bodyid[pairs] == 0
    if static.all(1).any() or model.npair:
        raise ValueError("Expected implicit robot and static terrain pairs")
    terrain = static.any(1)
    ids = np.flatnonzero(terrain)
    fixed = pairs[ids, static[ids].argmax(1)]
    moving = pairs[ids, static[ids].argmin(1)]
    if (model.geom_type[fixed] == mujoco.mjtGeom.mjGEOM_PLANE).any():
        raise ValueError("Course bounds require finite terrain")
    bodies, group = np.unique(moving, return_inverse=True)
    # A collision requires overlapping inflated bounding spheres. Include
    # every grid cell touched by the resulting interval, even across tiles.
    radius = model.geom_rbound + np.abs(model.geom_margin) + np.abs(model.geom_gap)
    extent = (radius[fixed] + radius[moving] + 0.001)[:, None]
    xy = model.geom_pos[fixed, :2]
    lo = np.floor((xy - extent) / CELL).astype(np.int64)
    hi = np.floor((xy + extent) / CELL).astype(np.int64)
    origin = lo.min(0)
    shape = hi.max(0) - origin + 1
    span = hi - lo + 1
    counts = span.prod(1)
    row = np.repeat(np.arange(len(ids)), counts)
    offset = np.arange(len(row)) - np.repeat(counts.cumsum() - counts, counts)
    x, y = (lo[row] - origin).T
    x += offset // span[row, 1]
    y += offset % span[row, 1]
    key = (group[row] * shape[0] + x) * shape[1] + y
    ends = np.bincount(key, minlength=len(bodies) * shape.prod()).cumsum()
    if ends[-1] >= 2**31:
        raise ValueError("Course collision index too large")
    return (
        bodies,
        origin,
        shape,
        np.r_[0, ends],
        ids[row[key.argsort(kind="stable")]],
        ~terrain,
    )


def make_kernel(m):
    check = driver._broadphase_filter(m.opt.broadphase_filter, 1, 1, 1, 1)
    emit = driver._add_geom_pair

    @wp.kernel(module="unique", enable_backward=False)
    def candidates(
        moving: wp.array[int],
        offsets: wp.array[int],
        indices: wp.array[int],
        x0: int,
        y0: int,
        nx: int,
        ny: int,
        types: wp.array[int],
        aabb: wp.array3d[wp.vec3],
        radius: wp.array2d[float],
        margin: wp.array2d[float],
        gap: wp.array2d[float],
        pairs: wp.array[wp.vec2i],
        pairids: wp.array[wp.vec2i],
        pos: wp.array2d[wp.vec3],
        rot: wp.array2d[wp.mat33],
        limit: int,
        count: wp.array[int],
        out: wp.array[wp.vec2i],
        outids: wp.array[wp.vec2i],
        worlds: wp.array[int],
    ):
        w, g, lane = wp.tid()
        p = pos[w, moving[g]]
        x = int(wp.floor(p[0] / wp.static(CELL))) - x0
        y = int(wp.floor(p[1] / wp.static(CELL))) - y0
        if x < 0 or y < 0 or x >= nx or y >= ny:
            return
        cell = (g * nx + x) * ny + y
        for j in range(offsets[cell] + lane, offsets[cell + 1], wp.static(LANES)):
            i = indices[j]
            pair = pairs[i]
            a = pair[0]
            b = pair[1]
            if check(aabb, radius, margin, gap, pos, rot, a, b, w):
                emit(
                    limit,
                    a,
                    b,
                    types[a],
                    types[b],
                    w,
                    pairids[i],
                    count,
                    out,
                    outids,
                    worlds,
                )

    return candidates


def capture(sim, model):
    m = sim.wp_model
    if not sim.use_cuda_graph or any(
        v.shape[0] != 1
        for v in (m.geom_aabb, m.geom_rbound, m.geom_margin, m.geom_gap, m.geom_dataid)
    ):
        raise ValueError(
            "Indexed course collision requires a shared static model and CUDA graphs"
        )
    pairs = m.nxn_geom_pair_filtered.numpy()
    tags = m.nxn_pairid_filtered.numpy()
    if (
        tags[:, 1] >= 0
    ).any() or model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP:
        raise ValueError("Unsupported sensor pairs or sleeping")
    moving, origin, shape, offsets, ids, internal = index(model, pairs)

    def array(v, dtype=int):
        return wp.array(
            np.ascontiguousarray(v, dtype=np.int32), dtype=dtype, device=sim.wp_device
        )

    robot = copy.copy(m)
    robot.nxn_geom_pair_filtered = array(pairs[internal], wp.vec2i)
    robot.nxn_pairid_filtered = array(tags[internal], wp.vec2i)
    arrays = [array(v) for v in (moving, offsets, ids)]
    kernel = make_kernel(m)
    original = driver.nxn_broadphase

    def launch(model_arg, d, ctx, awake_prev=None):
        if model_arg is not m:
            return original(model_arg, d, ctx, awake_prev)
        if awake_prev is not None:
            raise ValueError("Unexpected incremental collision pass")
        original(robot, d, ctx)
        wp.launch(
            kernel,
            dim=(d.nworld, len(moving), LANES),
            inputs=[
                *arrays,
                *map(int, origin),
                *map(int, shape),
                m.geom_type,
                m.geom_aabb,
                m.geom_rbound,
                m.geom_margin,
                m.geom_gap,
                m.nxn_geom_pair_filtered,
                m.nxn_pairid_filtered,
                d.geom_xpos,
                d.geom_xmat,
                d.naconmax,
            ],
            outputs=[
                d.ncollision,
                ctx.collision_pair,
                ctx.collision_pairid,
                ctx.collision_worldid,
            ],
        )

    # Capture happens before the collection thread exists. Retain every GPU
    # allocation referenced by the graphs, then restore the library function.
    with patch.object(driver, "nxn_broadphase", launch):
        sim.create_graph()
    sim.course_collision_storage = (robot, arrays, kernel)
