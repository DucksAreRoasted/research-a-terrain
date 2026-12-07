"""On-demand geometry for logged or imagined poses. Nothing is stored in replay."""

from functools import lru_cache

import mujoco
import numpy as np

from research_a.perception.frames import heading
from research_a.perception.observations import PELVIS_GRID, SOLE_GRID, sole_bases
from research_a.robots.g1 import FEET_NAMES, PLAYGROUND
from research_a.simulation.walking import walking_scene
from research_a.terrain_query.query import Terrain
from research_a.terrains.generator import terrain_xml
from research_a.terrains.library import config_from_id
from research_a.terrains.surface import Surface


class CollisionSurface(Surface):
    """Use MJCF's own edge convention at the exterior of the generated tile."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

    def sample(self, xy):
        z = super().sample(xy)
        local = xy + self.spawn[:2]
        border = (np.minimum(abs(local), abs(local - self.cfg.size)) <= 1e-8).any(
            axis=-1
        )
        if border.any():
            if not hasattr(self, "model"):
                self.model = mujoco.MjModel.from_xml_string(terrain_xml(self.cfg))
                self.data = mujoco.MjData(self.model)
                mujoco.mj_forward(self.model, self.data)
            for index in np.flatnonzero(border):
                p = xy.reshape(-1, 2)[index]
                dist = mujoco.mj_ray(
                    self.model,
                    self.data,
                    np.r_[p, 5.0],
                    np.array([0.0, 0.0, -1.0]),
                    None,
                    True,
                    -1,
                    None,
                )
                z.flat[index] = 5.0 - dist if dist >= 0 else np.nan
        return z


@lru_cache(maxsize=16)
def surface(terrain_id):
    return CollisionSurface(config_from_id(terrain_id))


def differentiable_snapshot(terrain_id, pose, **kwargs):
    """Optional Warp interface for a single pose. Grid creation is outside AD."""
    pose = np.asarray(pose)[:7]
    return Terrain.from_surface(surface(terrain_id), pose, heading(pose)[1], **kwargs)


class TerrainQuery:
    """Batch exact top surfaces. State starts with world qpos (36), then optional qvel."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND))
        self.fk = mujoco.MjData(self.model)
        self.feet = [self.model.geom(name).id for name in FEET_NAMES]

    def query(self, terrain_id, state, *, sole_bottom=False):
        """Default: replay box centers. For WM use centers of the actual bottom faces."""
        s = np.asarray(state)
        if s.ndim < 1 or s.shape[-1] not in (36, 71) or not np.isfinite(s).all():
            raise ValueError("Expected finite G1 qpos or state")
        shape = s.shape[:-1]
        ids = np.broadcast_to(terrain_id, shape).reshape(-1)
        pos = s[..., :36].reshape(-1, 36)
        xy = np.empty((len(pos), 68, 2))
        centers = np.empty((len(pos), 2, 3))
        for i, p in enumerate(pos):
            basis = heading(p[:7])[1]
            self.fk.qpos[:] = p
            mujoco.mj_kinematics(self.model, self.fk)
            centers[i] = self.fk.geom_xpos[self.feet]
            if sole_bottom:
                # Box local -z face, including the horizontal shift of tilted feet.
                normal = self.fk.geom_xmat[self.feet].reshape(2, 3, 3)[:, :, 2]
                centers[i] -= normal * self.model.geom_size[self.feet, 2, None]
            axes = sole_bases(self.fk.geom_xmat[self.feet], basis)
            xy[i, 0] = p[:2]
            xy[i, 1:36] = PELVIS_GRID.reshape(-1, 2) @ basis + p[:2]
            xy[i, 36:38] = centers[i, :, :2]
            xy[i, 38:] = (
                SOLE_GRID.reshape(-1, 2) @ axes + centers[i, :, None, :2]
            ).reshape(30, 2)
        z = np.empty(xy.shape[:-1])
        for tid in np.unique(ids):
            select = ids == tid
            z[select] = surface(str(tid)).sample(xy[select])
        height = (z - pos[:, 2, None]).reshape(*shape, 68)
        return {
            "xy_world": xy.reshape(*shape, 68, 2),
            "height": height,
            "valid": np.isfinite(height),
            "pelvis": height[..., 1:36].reshape(*shape, 7, 5),
            "feet": height[..., 38:].reshape(*shape, 2, 5, 3),
            "foot_centers_world": centers.reshape(*shape, 2, 3),
        }
