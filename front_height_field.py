"""Bilinear height queries in the pelvis heading frame: x forward and y left."""

import numpy as np
import warp as wp

FRONT_PITCH_M = 0.05
FRONT_SHAPE = (60, 60)
# Center coordinates in units of grid pitch. The pelvis is on the rear boundary.
_CENTER_OFFSETS = (0.5, 0.5 - FRONT_SHAPE[1] / 2)


def front_centers():
    x = (np.arange(FRONT_SHAPE[0]) + 0.5) * FRONT_PITCH_M
    y = (np.arange(FRONT_SHAPE[1]) + 0.5) * FRONT_PITCH_M - FRONT_SHAPE[
        1
    ] * FRONT_PITCH_M / 2
    return np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)


@wp.func
def _center(i: int, offset: float, inv_pitch: float):
    # Round the true metric center to float32 just once, exactly like the input grid.
    return float((wp.float64(i) + wp.float64(offset)) / wp.float64(inv_pitch))


@wp.func
def _lower(p: float, offset: float, inv_pitch: float, n: int):
    i = wp.clamp(int(wp.floor(p * inv_pitch - offset)), 0, n - 2)
    if i > 0 and p < _center(i, offset, inv_pitch):
        return i - 1
    if i < n - 2 and p >= _center(i + 1, offset, inv_pitch):
        return i + 1
    return i


@wp.kernel
def _query(
    z: wp.array2d(dtype=wp.float32),
    observed: wp.array2d(dtype=wp.bool),
    xy: wp.array(dtype=wp.vec2),
    offset: wp.vec2,
    inv_pitch: float,
    jump: float,
    out: wp.array(dtype=wp.float32),
    valid: wp.array(dtype=wp.bool),
):
    k = wp.tid()
    x = xy[k][0]
    y = xy[k][1]
    if not wp.isfinite(x) or not wp.isfinite(y):
        return
    if (
        x < _center(0, offset[0], inv_pitch)
        or x > _center(z.shape[0] - 1, offset[0], inv_pitch)
        or y < _center(0, offset[1], inv_pitch)
        or y > _center(z.shape[1] - 1, offset[1], inv_pitch)
    ):
        return
    ix = _lower(x, offset[0], inv_pitch, z.shape[0])
    iy = _lower(y, offset[1], inv_pitch, z.shape[1])
    x0 = _center(ix, offset[0], inv_pitch)
    y0 = _center(iy, offset[1], inv_pitch)
    u = (x - x0) / (_center(ix + 1, offset[0], inv_pitch) - x0)
    v = (y - y0) / (_center(iy + 1, offset[1], inv_pitch) - y0)

    a = z[ix, iy]
    b = z[ix + 1, iy]
    c = z[ix, iy + 1]
    d = z[ix + 1, iy + 1]
    va = observed[ix, iy] and wp.isfinite(a)
    vb = observed[ix + 1, iy] and wp.isfinite(b)
    vc = observed[ix, iy + 1] and wp.isfinite(c)
    vd = observed[ix + 1, iy + 1] and wp.isfinite(d)
    if (
        va
        and vb
        and vc
        and vd
        and wp.max(wp.max(a, b), wp.max(c, d)) - wp.min(wp.min(a, b), wp.min(c, d))
        <= jump
    ):
        out[k] = (1.0 - v) * ((1.0 - u) * a + u * b) + v * ((1.0 - u) * c + u * d)
    else:
        # On the boundary, only vertices with nonzero weights are necessary.
        # Avoid multiplying an invalid corner height (NaN) by zero.
        at_left = u == 0.0
        at_right = u == 1.0
        at_low = v == 0.0
        at_high = v == 1.0
        if (at_left or at_right) and (at_low or at_high):
            i = ix + int(at_right)
            j = iy + int(at_high)
            if not observed[i, j] or not wp.isfinite(z[i, j]):
                return
            out[k] = z[i, j]
        elif at_left and va and vc and wp.abs(a - c) <= jump:
            out[k] = (1.0 - v) * a + v * c
        elif at_right and vb and vd and wp.abs(b - d) <= jump:
            out[k] = (1.0 - v) * b + v * d
        elif at_low and va and vb and wp.abs(a - b) <= jump:
            out[k] = (1.0 - u) * a + u * b
        elif at_high and vc and vd and wp.abs(c - d) <= jump:
            out[k] = (1.0 - u) * c + u * d
        else:
            return
    valid[k] = True


def sample_front_height_wp(height, valid, xy, *, max_jump_m=0.05):
    """Differentiable query on Warp arrays. Track height and/or xy with wp.Tape.

    Inputs are float32[x,y], bool[x,y], and a 1-D array of vec2 positions in metres.
    Returns float32[N] (NaN for unavailable queries) and bool[N] on the input device.
    max_jump_m=None allows ordinary bilinear interpolation across observed height jumps.
    """
    if height.shape != FRONT_SHAPE or valid.shape != FRONT_SHAPE:
        raise ValueError(f"Expected height and valid grids of shape {FRONT_SHAPE}")
    if (
        height.dtype != wp.float32
        or valid.dtype != wp.bool
        or xy.dtype != wp.vec2
        or xy.ndim != 1
    ):
        raise TypeError(
            "Expected float32 heights, bool mask and a vector of vec2 queries"
        )
    if not (height.device == valid.device == xy.device):
        raise ValueError("All input arrays must be on the same device")
    if max_jump_m is not None and (not np.isfinite(max_jump_m) or max_jump_m < 0):
        raise ValueError("max_jump_m must be nonnegative and finite, or None")
    jump = float("inf") if max_jump_m is None else float(max_jump_m)
    out = wp.full(
        xy.shape,
        float("nan"),
        dtype=wp.float32,
        device=xy.device,
        requires_grad=height.requires_grad or xy.requires_grad,
    )
    accepted = wp.zeros(xy.shape, dtype=wp.bool, device=xy.device)
    if xy.size:
        wp.launch(
            _query,
            xy.size,
            inputs=[
                height,
                valid,
                xy,
                wp.vec2(*_CENTER_OFFSETS),
                1.0 / FRONT_PITCH_M,
                jump,
            ],
            outputs=[out, accepted],
            device=xy.device,
        )
    return out, accepted


def sample_front_height(height, valid, xy, *, max_jump_m=0.05):
    """NumPy inference adapter. xy[...,2] uses the same local axes as front_height."""
    xy = np.asarray(xy)
    if xy.ndim < 1 or xy.shape[-1] != 2:
        raise ValueError("Expected query coordinates with last dimension 2")
    heights, accepted = sample_front_height_wp(
        wp.array(np.asarray(height, dtype=np.float32), dtype=wp.float32, device="cpu"),
        wp.array(np.asarray(valid, dtype=bool), dtype=wp.bool, device="cpu"),
        wp.array(xy.reshape(-1, 2).astype(np.float32), dtype=wp.vec2, device="cpu"),
        max_jump_m=max_jump_m,
    )
    return heights.numpy().reshape(xy.shape[:-1]), accepted.numpy().reshape(
        xy.shape[:-1]
    )
