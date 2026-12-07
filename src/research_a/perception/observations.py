"""Depth-only local observations using estimated pelvis pose and encoder FK."""

import mujoco
import numpy as np

from research_a.perception.foothold_mask import clearance
from research_a.perception.memory import FRONT, TerrainMemory, window
from research_a.perception.short_map import (
    HeightLayers,
    ShortTerrainMap,
    height_uncertainty,
)
from research_a.robots.g1 import FEET_NAMES
from research_a.simulation.sensors import MOUNT, camera_rays
from research_a.terrain_query.interpolation import front_centers

# Metres, indexed by forward row then leftward column.
PELVIS_GRID = window(np.arange(-30, 91, 20) / 100, np.arange(-40, 41, 20) / 100)
SOLE_GRID = window(np.arange(-10, 11, 5) / 100, np.arange(-4, 5, 4) / 100)


def sole_bases(geom_xmat, pelvis_basis):
    forward = geom_xmat.reshape(-1, 3, 3)[:, :2, 0]
    norm = np.linalg.norm(forward, axis=1, keepdims=True)
    fallback = np.tile(pelvis_basis[0], (len(forward), 1))
    forward = np.divide(forward, norm, out=fallback, where=norm > 1e-8)
    left = np.column_stack((-forward[:, 1], forward[:, 0]))
    return np.stack((forward, left), axis=1)


def _point_cloud_layers(memory, xy, t, step):
    height, age = memory.sample(xy, t, step)
    valid = np.isfinite(height)
    ticks = np.full(height.shape, -1, np.int32)
    if memory.max_age_steps is not None:
        for ij in zip(*np.nonzero(valid)):
            key = tuple(np.floor(xy[ij] / memory.cell_size).astype(int))
            ticks[ij] = step - memory.cells[key][2]
    return HeightLayers(height, valid, height_uncertainty(height), age, ticks)


def front_sensor_pixels():
    """Fixed camera beams nearest the legacy forward grid on a nominal level floor."""
    rays = camera_rays()
    targets = np.dstack((FRONT, np.full(FRONT.shape[:2], -0.755))) - MOUNT
    targets /= np.linalg.norm(targets, axis=-1, keepdims=True)
    indices = (targets @ rays.reshape(-1, 3).T).argmax(axis=-1)
    if np.unique(indices).size != FRONT.shape[0] * FRONT.shape[1]:
        raise ValueError("The forward grid must select 35 distinct camera rays")
    return np.unravel_index(indices, rays.shape[:2])


class FrontSensorMap:
    """Only the 35 measured returns cross this interface into the rolling map."""
    def __init__(self, max_age_steps):
        self.memory = TerrainMemory(max_age_steps=max_age_steps, cell_size=0.05)

    def sample(self, returns, pose, rotation, basis, centers, foot_bases, t, step):
        if returns.shape != (7, 5, 3):
            raise ValueError("Expected 7 by 5 forward sensor returns in pelvis coordinates")
        world = returns[np.isfinite(returns).all(axis=-1)] @ rotation.T + pose[:3]
        forward = (world[:, :2] - pose[:2]) @ basis[0]
        self.memory.update(world[forward > 0], t, step)
        if foot_bases is None:
            foot_bases = np.broadcast_to(basis, (len(centers), 2, 2))
        sole_xy = np.einsum("abi,sij->sabj", SOLE_GRID, foot_bases) + centers[:, None, None, :]
        result = {"sensor_7x5_local": returns.astype("f"), "grid_origin_z": pose[2]}
        for name, xy in (("pelvis_grid", PELVIS_GRID @ basis + pose[:2]), ("sole_grid", sole_xy)):
            layers = _point_cloud_layers(self.memory, xy, t, step)
            result[name + "_height"] = (layers.height - pose[2]).astype("f")
            result[name + "_valid"] = layers.valid
            result[name + "_uncertainty_m"] = layers.uncertainty_m
            result[name + "_age_s"] = layers.age_s.astype("f")
            result[name + "_age_steps"] = layers.age_steps
        return result


class TerrainWindows:
    def __init__(self, max_age_steps, *, foothold_margin_m=None):
        self.foothold_margin_m = foothold_margin_m
        self.short_map = ShortTerrainMap(max_age_steps)
        self.front = front_centers()
        axis = (np.arange(40) + 0.5) * 0.02 - 0.4
        self.soles = window(axis, axis)
        self.memories = [
            TerrainMemory(max_age_steps=max_age_steps, cell_size=pitch) for pitch in (0.05, 0.02)
        ]

    def sample_at_centers(self, local, pose, centers, t, step, rotation, basis, foot_bases=None):
        organized = local.ndim == 3
        cloud = local.reshape(-1, 3)
        points = cloud[np.isfinite(cloud).all(axis=1)] @ rotation.T + pose[:3]
        planar = (points[:, :2] - pose[:2]) @ basis.T
        points = points[(planar[:, 0] >= 0) & (planar[:, 0] < 3.0) & (abs(planar[:, 1]) < 1.5)]
        front_xy = self.front @ basis + pose[:2]
        foot_xy = self.soles @ basis + centers[:, None, None, :]
        result = {}
        for name, memory, xy in zip(("front", "feet"), self.memories, (front_xy, foot_xy), strict=True):
            origin_z = pose[2]
            if name == "front" and organized:
                layers = self.short_map.sample_layers(local, pose, rotation, basis, xy, t, step)
                height, age = layers.height, layers.age_s
                result["front_valid"] = layers.valid
                result["front_uncertainty_m"] = layers.uncertainty_m
                result["front_age_steps"] = layers.age_steps
                origin_z += self.short_map.z_offset
                result["front_origin_z"] = origin_z
            else:
                memory.update(points, t, step)
                if name == "front":
                    layers = _point_cloud_layers(memory, xy, t, step)
                    height, age = layers.height, layers.age_s
                    result["front_valid"] = layers.valid
                    result["front_uncertainty_m"] = layers.uncertainty_m
                    result["front_age_steps"] = layers.age_steps
                else:
                    height, age = memory.sample(xy, t, step)
            result[name + "_height"] = (height - origin_z).astype("f")
            result[name + "_age_s"] = age.astype("f")
            if name == "feet" and self.foothold_margin_m is not None:
                distance = clearance(memory, xy, t, step, self.foothold_margin_m)
                result["feet_allowed"] = np.isfinite(height) & (distance > self.foothold_margin_m + 1e-9)
        origin_z = result.setdefault("front_origin_z", pose[2])
        if organized:
            result["grid_origin_z"] = origin_z
            if foot_bases is None:
                foot_bases = np.broadcast_to(basis, (len(centers), 2, 2))
            sole_xy = np.einsum("abi,sij->sabj", SOLE_GRID, foot_bases) + centers[:, None, None, :]
            for name, xy in (("pelvis_grid", PELVIS_GRID @ basis + pose[:2]), ("sole_grid", sole_xy)):
                layers = self.short_map.query_layers(xy)
                result[name + "_height"] = (layers.height - origin_z).astype("f")
                result[name + "_valid"] = layers.valid
                result[name + "_uncertainty_m"] = layers.uncertainty_m
                result[name + "_age_s"] = layers.age_s.astype("f")
                result[name + "_age_steps"] = layers.age_steps
        return result


class DenseObservations(TerrainWindows):
    def __init__(self, model, max_age_steps, *, foothold_margin_m=None):
        super().__init__(max_age_steps, foothold_margin_m=foothold_margin_m)
        self.model = model
        self.fk = mujoco.MjData(model)
        self.foot_ids = [model.geom(name).id for name in FEET_NAMES]

    def sample(self, local, pose, joints, t, step, rotation, basis):
        self.fk.qpos[:7] = pose
        self.fk.qpos[7:] = joints
        mujoco.mj_kinematics(self.model, self.fk)
        centers = self.fk.geom_xpos[self.foot_ids, :2]
        foot_bases = sole_bases(self.fk.geom_xmat[self.foot_ids], basis)
        return self.sample_at_centers(local, pose, centers, t, step, rotation, basis, foot_bases)
