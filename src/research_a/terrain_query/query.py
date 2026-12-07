"""Research A. A frozen, pelvis-heading raster; metres, x forward, y left."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from research_a.perception.observations import PELVIS_GRID, SOLE_GRID
from research_a.terrain_query.interpolation import _query

PITCH = 0.02
OFFSET = (-40, -40)
GRID = (
    np.stack(np.meshgrid(np.arange(-40, 81), np.arange(-40, 41), indexing="ij"), -1)
    * PITCH
)


@wp.kernel
def _place(
    centers: wp.array(dtype=wp.vec2),
    angles: wp.array(dtype=float),
    offsets: wp.array(dtype=wp.vec2),
    points: wp.array(dtype=wp.vec2),
):
    k = wp.tid()
    i = k // offsets.shape[0]
    p = offsets[k % offsets.shape[0]]
    c = wp.cos(angles[i])
    s = wp.sin(angles[i])
    points[k] = centers[i] + wp.vec2(c * p[0] - s * p[1], s * p[0] + c * p[1])


def patch_offsets(size=(7, 7), resolution=0.04):
    nx, ny = size
    pitch = np.broadcast_to(resolution, (2,))
    if min(nx, ny) < 1 or not np.all(np.isfinite(pitch) & (pitch > 0)):
        raise ValueError("Expected positive size and spacing")
    return (
        np.stack(
            np.meshgrid(
                np.arange(nx) - (nx - 1) / 2,
                np.arange(ny) - (ny - 1) / 2,
                indexing="ij",
            ),
            -1,
        )
        * pitch
    )


@dataclass
class Query:
    height: np.ndarray
    valid: np.ndarray
    uncertainty_m: np.ndarray
    age_steps: np.ndarray
    xy: np.ndarray
    interior: np.ndarray  # accepted and strictly inside a cell


class Terrain:
    def __init__(
        self,
        height,
        valid,
        uncertainty_m=None,
        age_steps=None,
        *,
        max_jump_m=0.05,
        device="cpu",
        track_height=False,
    ):
        shape = GRID.shape[:2]
        if any(
            np.shape(a) != shape
            for a in (height, valid, uncertainty_m, age_steps)
            if a is not None
        ):
            raise ValueError(f"Expected layers of shape {shape}")
        if not np.isfinite(max_jump_m) or max_jump_m < 0:
            raise ValueError("Invalid jump threshold")
        self.jump = float(max_jump_m)
        self.z = wp.array(
            np.asarray(height, "f"),
            dtype=float,
            device=device,
            requires_grad=track_height,
        )
        self.mask = wp.array(np.asarray(valid, bool), dtype=wp.bool, device=device)
        self.u = (
            np.full(shape, np.nan, "f")
            if uncertainty_m is None
            else np.array(uncertainty_m, "f")
        )
        self.age = (
            np.full(shape, -1, np.int32)
            if age_steps is None
            else np.array(age_steps, np.int32)
        )

    @classmethod
    def from_memory(cls, memory, pose, basis, **kwargs):
        """Read the latest ShortTerrainMap without advancing the history."""
        layers = memory.query_layers(GRID @ basis + pose[:2])
        return cls(
            layers.height - (pose[2] + memory.z_offset),
            layers.valid,
            layers.uncertainty_m,
            layers.age_steps,
            **kwargs,
        )

    @classmethod
    def from_replay(cls, data, frame, **kwargs):
        if not np.array_equal(data["offset"], OFFSET) or float(data["pitch"]) != PITCH:
            raise ValueError("Snapshot geometry mismatch")
        return cls(
            *(
                data[k][frame]
                for k in ("height", "valid", "uncertainty_m", "age_steps")
            ),
            **kwargs,
        )

    @classmethod
    def from_surface(cls, surface, pose, basis, **kwargs):
        z = surface.sample(GRID @ basis + pose[:2]) - pose[2]
        return cls(z, np.isfinite(z), **kwargs)

    def query_wp(self, xy):
        """Flat vec2 batch. Retain the Warp graph for arbitrary downstream losses."""
        if xy.ndim != 1 or xy.dtype != wp.vec2 or xy.device != self.z.device:
            raise ValueError("Expected 1D vec2 array on the map device")
        out = wp.full(
            xy.shape,
            float("nan"),
            dtype=float,
            device=xy.device,
            requires_grad=xy.requires_grad or self.z.requires_grad,
        )
        ok = wp.zeros(xy.shape, dtype=wp.bool, device=xy.device)
        if xy.size:
            wp.launch(
                _query,
                xy.size,
                inputs=[
                    self.z,
                    self.mask,
                    xy,
                    wp.vec2(*OFFSET),
                    1.0 / PITCH,
                    self.jump,
                ],
                outputs=[out, ok],
                device=xy.device,
            )
        return out, ok

    def query_patch_wp(self, centers, yaw, size=(7, 7), resolution=0.04):
        """Differentiable w.r.t. center and yaw. Flat output ordered center, x, y."""
        if (
            centers.shape != yaw.shape
            or centers.ndim != 1
            or centers.device != yaw.device
        ):
            raise ValueError("Expected one yaw per center on the same device")
        offsets = wp.array(
            patch_offsets(size, resolution).reshape(-1, 2),
            dtype=wp.vec2,
            device=centers.device,
        )
        xy = wp.empty(
            centers.size * offsets.size,
            dtype=wp.vec2,
            device=centers.device,
            requires_grad=centers.requires_grad or yaw.requires_grad,
        )
        if xy.size:
            wp.launch(
                _place,
                xy.size,
                inputs=[centers, yaw, offsets],
                outputs=[xy],
                device=centers.device,
            )
        return self.query_wp(xy)

    def query(self, xy):
        xy = np.asarray(xy, "f")
        if xy.shape[-1:] != (2,):
            raise ValueError("Expected (..., 2) coordinates")
        q = xy.reshape(-1, 2)
        z, v = self.query_wp(wp.array(q, dtype=wp.vec2, device=self.z.device))
        shape = xy.shape[:-1]
        ok = v.numpy().reshape(shape)
        # Use only nonzero-weight vertices. Report the oldest contributing
        # observation and largest disagreement; never invent missing metadata.
        axes = (GRID[:, 0, 0].astype("f"), GRID[0, :, 1].astype("f"))
        idx = [
            np.clip(np.searchsorted(a, q[:, i], side="right") - 1, 0, len(a) - 2)
            for i, a in enumerate(axes)
        ]
        lo, hi = [np.stack([a[j + d] for a, j in zip(axes, idx)], -1) for d in (0, 1)]
        inside = ((q > lo) & (q < hi)).all(1).reshape(shape) & ok
        u = np.zeros(len(q), "f")
        age = np.zeros(len(q), np.int32)
        unknown = ~ok.ravel()
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            take = (q[:, 0] != (lo if i else hi)[:, 0]) & (
                q[:, 1] != (lo if j else hi)[:, 1]
            )
            at = (idx[0] + i, idx[1] + j)
            u = np.where(take, np.maximum(u, self.u[at]), u)
            age = np.where(take, np.maximum(age, self.age[at]), age)
            unknown = unknown | (take & (self.age[at] < 0))
        return Query(
            z.numpy().reshape(shape),
            ok,
            np.where(ok, u.reshape(shape), np.nan),
            np.where(unknown, -1, age).reshape(shape),
            xy,
            inside,
        )

    def _grid(self, centers, yaw, offsets):
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)
        return self.query(
            np.asarray(centers)[..., None, None, :]
            + np.einsum("abi,...ij->...abj", offsets, rot)
        )

    def query_pelvis(self, center=(0.0, 0.0), yaw=0.0):
        return self._grid(center, yaw, PELVIS_GRID)

    def query_feet(self, centers, yaw=0.0):
        return self._grid(centers, yaw, SOLE_GRID)

    def query_patch(self, centers, size=(7, 7), resolution=0.04, yaw=0.0):
        return self._grid(centers, yaw, patch_offsets(size, resolution))

    def gradient(self, xy):
        """dZ/dXY via reverse mode. Withhold derivatives at knots and invalid points."""
        result = self.query(xy)
        grad = np.full_like(result.xy, np.nan)
        if result.interior.any():
            q = wp.array(
                result.xy[result.interior],
                dtype=wp.vec2,
                device=self.z.device,
                requires_grad=True,
            )
            # Avoid accumulating into a caller's trainable raster.
            from copy import copy

            view = copy(self)
            if self.z.requires_grad:
                view.z = wp.clone(self.z, requires_grad=False)
            with wp.Tape() as tape:
                z, _ = view.query_wp(q)
            tape.backward(grads={z: wp.ones_like(z, requires_grad=False)})
            grad[result.interior] = q.grad.numpy()
        return grad
