"""Use an Actor's own physical transfer states on already-local flat curriculum starts."""

import mujoco
import numpy as np
import torch
import warp as wp

from research_a.robots.g1 import FEET_NAMES


class RecoveryStarts:
    def __init__(self, bank, env, seed, used=0):
        self.bank = bank
        self.used = used
        self.contacts = torch.zeros(
            (env.num_envs, 2), dtype=torch.bool, device=env.device
        )
        states = bank["states"]
        n = len(states["world"])
        if n == 0 or bank["manifest"]["level"] != 0:
            raise ValueError("Recovery starts require captured level-zero states")
        shapes = {
            "qpos_local": 36,
            "qvel": 35,
            "ctrl": 29,
            "warmstart": 35,
            "contact": 2,
        }
        for key, width in shapes.items():
            x = states[key]
            if x.shape != (n, width) or not x.isfinite().all():
                raise ValueError(f"Invalid recovery-start field {key}")
        self.states = {k: states[k].to(env.device) for k in shapes}
        self.order = torch.randperm(
            n, generator=torch.Generator().manual_seed(seed)
        ).to(env.device)

    def place(self, env, rows, indices):
        """Keep destination XY. Copy the relative height, orientation, velocities and controls."""
        pose = self.states["qpos_local"][indices, 2:].clone()
        pose[:, 0] += env.origins[rows, 2]
        env.qpos[rows, 2:] = pose
        env.qvel[rows] = self.states["qvel"][indices]
        env.ctrl[rows] = self.states["ctrl"][indices]
        wp.to_torch(env.sim.wp_data.qacc_warmstart)[rows] = self.states["warmstart"][
            indices
        ]
        self.contacts[rows] = self.states["contact"][indices]

    def reset(self, env, ids):
        rows = torch.arange(env.num_envs, device=env.device) if ids is None else ids
        self.contacts[rows] = False
        local_flat = (env.draw[1][rows] == 0) & env.draw[3][rows]
        selected = rows[local_flat]
        if len(selected):
            slots = (torch.arange(len(selected), device=env.device) + self.used) % len(
                self.order
            )
            self.place(env, selected, self.order[slots])
            self.used += len(selected)

    def state_dict(self):
        return {"bank": self.bank, "used": self.used}


def describe_transfer(load, trace, side):
    """'load' labels post-step frames; trace[0] is the reset before the first force sample."""
    force = np.asarray(load)
    off = (force[:, side] <= 10) & (force[:, 1 - side] >= 35)
    loaded = force[:, side] >= 35
    release_pairs = np.flatnonzero(off[1:] & off[:-1]) + 1
    if not len(release_pairs) or not loaded[-2:].all():
        raise ValueError("Missing confirmed release or reload")
    last_off = int(release_pairs[-1])
    prior = np.flatnonzero(loaded[1:last_off] & loaded[: last_off - 1]) + 1
    anchor = int(prior[-1]) + 1 if len(prior) else 0
    # Of the last two loaded post-step frames, the earlier is the landing.
    landing = len(force) - 1
    path = np.asarray(trace, dtype=float)
    airborne = np.flatnonzero(off & (np.arange(len(off)) + 1 > anchor)) + 1
    if not len(airborne):
        raise ValueError("No unloaded frames between stance and landing")
    delta = path[landing, :2] - path[anchor, :2]
    return {
        "prior_stance": bool(len(prior)),
        "anchor_tick": anchor,
        "landing_tick": landing,
        "unloaded_frames": len(airborne),
        "dx_m": float(delta[0]),
        "dy_m": float(delta[1]),
        "displacement_m": float(np.linalg.norm(delta)),
        "peak_clearance_m": float(path[airborne, 3].max()),
        "over_flat_tile": bool(path[anchor : landing + 1, 4].all()),
    }


def is_forward_step(row):
    """Require a measured stance, signed forward landing and whole-foot clearance."""
    return (
        row["prior_stance"]
        and row["over_flat_tile"]
        and row["dx_m"] >= 0.05
        and row["peak_clearance_m"] >= 0.02
    )


def foot_trace(model, qpos, field, origin, *, data=None):
    site = model.site(FEET_NAMES[field])
    body = site.bodyid.item()
    ids = np.flatnonzero(
        (model.geom_bodyid == body)
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)
        & (model.geom_contype != 0)
    )
    if len(ids) != 7:
        raise ValueError("Expected seven colliding capsules per foot")
    radius, half = model.geom_size[ids, :2].T
    anchor = site.pos.copy()
    first = model.geom(FEET_NAMES[field] + "1_collision")
    anchor[2] = first.pos[2] - first.size[0]
    if data is None:
        data = mujoco.MjData(model)
    rows = []
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        center = data.xpos[body] + data.xmat[body].reshape(3, 3) @ anchor - origin
        axes = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
        capsule_center = data.geom_xpos[ids] - origin
        extent = abs(axes) * half[:, None] + radius[:, None]
        lowest = (capsule_center[:, 2] - extent[:, 2]).min()
        inside = (
            (capsule_center[:, :2] - extent[:, :2] >= 0)
            & (capsule_center[:, :2] + extent[:, :2] <= 8)
        ).all()
        rows.append([*center, float(lowest), bool(inside)])
    return rows
