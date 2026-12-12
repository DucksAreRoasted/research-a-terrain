"""Batched equivalent of foot_trace and the forward landing predicate."""

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from research_a.models.rollout import unpack
from research_a.online.dynamics import FlatGeometry
from research_a.robots.g1 import FEET_NAMES


class LandingGeometry(FlatGeometry):
    def __init__(self, model, device):
        # Match the CPU MuJoCo reference at the displacement and clearance cutoffs.
        super().__init__(model, device, dtype=torch.float64)
        ids = []
        for name in FEET_NAMES:
            indices = np.flatnonzero(
                (model.geom_bodyid == model.site(name).bodyid[0])
                & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)
                & (model.geom_contype != 0)
            )
            if len(indices) != 7:
                raise ValueError("Expected seven colliding capsules per foot")
            ids.append(indices)
        ids = np.stack(ids)
        axes = (
            Rotation.from_quat(model.geom_quat[ids].reshape(-1, 4), scalar_first=True)
            .as_matrix()[:, :, 2]
            .reshape(2, 7, 3)
        )
        self.centers = (
            torch.as_tensor(model.geom_pos[ids], device=device) - self.bottom[:, None]
        )
        self.half_axes = torch.as_tensor(
            axes * model.geom_size[ids, 1:2], device=device
        )
        self.radius = torch.as_tensor(model.geom_size[ids, :1], device=device)

    def trace(self, poses, side, origin):
        state = poses.double()
        state[:, 3:7] = torch.nn.functional.normalize(state[:, 3:7], dim=1)
        feet, rot = self.feet(unpack(state))
        row = torch.arange(len(side), device=side.device)
        center = feet[row, side] - origin
        transpose = rot[row, side].mT
        capsules = center[:, None] + self.centers[side] @ transpose
        extent = (self.half_axes[side] @ transpose).abs() + self.radius[side]
        low = capsules - extent
        inside = ((low[..., :2] >= 0) & ((capsules + extent)[..., :2] <= 8)).all((1, 2))
        return center, low[..., 2].amin(1), inside

    def forward_steps(self, poses, loads, worlds, side, tick, origins):
        # Poses start at reset. Force row i describes pose i+1. Ignore stale
        # buffer tails and evaluate only the interval between stance and landing.
        times = torch.arange(len(loads), device=loads.device)[:, None] + 1
        force = loads[:, worlds, side]
        off = (force <= 10) & (loads[:, worlds, 1 - side] >= 35)
        loaded = force >= 35
        end = times[1:]
        released = off[1:] & off[:-1] & (end <= tick)
        last_off = torch.where(released, end, 0).amax(0)
        prior = loaded[1:] & loaded[:-1] & (end < last_off)
        anchor = torch.where(prior, end, 0).amax(0)
        landing = tick - 1
        frame, event = ((times >= anchor) & (times <= landing) & (anchor > 0)).nonzero(
            as_tuple=True
        )
        world = worlds[event]
        center, low, inside = self.trace(
            poses[frame + 1, world], side[event], origins[world]
        )
        # Unique start/end indices. The output for events without stance is false.
        x = low.new_zeros(len(tick))
        delta = x.scatter_add(
            0,
            event,
            center[:, 0]
            * (
                (frame + 1 == landing[event]).double()
                - (frame + 1 == anchor[event]).double()
            ),
        )
        clear = (frame + 1 > anchor[event]) & off[frame, event] & (low >= 0.02)
        lifted = x.scatter_add(0, event, clear.double()) > 0
        left_tile = x.scatter_add(0, event, (~inside).double()) > 0
        return (anchor > 0) & lifted & ~left_tile & (delta >= 0.05)
