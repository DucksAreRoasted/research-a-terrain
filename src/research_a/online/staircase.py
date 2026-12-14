"""Local staircase pilot reusing the validated low-step model."""

from dataclasses import dataclass

import mujoco
import mujoco_warp
import numpy as np
import torch
import warp as wp

from research_a.online.env import FlatG1
from research_a.online.low_step import StepGeometry
from research_a.robots.g1 import CONTROL_DECIMATION


def steering(state, command, *, lateral_gain, yaw_gain, lateral_limit):
    p, r, _, v, _, _ = state
    yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    # Correct the world cross-track error through the body-left velocity channel.
    world_lateral = -lateral_gain * p[:, 1] - 0.15 * v[:, 1]
    body_lateral = world_lateral * yaw.cos() - command[:, 0] * yaw.sin()
    return torch.stack(
        (
            command[:, 0],
            body_lateral.clamp(-lateral_limit, lateral_limit),
            (-yaw_gain * yaw).clamp(-1, 1),
        ),
        dim=1,
    )


@dataclass(frozen=True)
class Staircase:
    rise: float = 0.06
    tread: float = 0.32
    count: int = 5
    half_width: float = 0.6

    @property
    def finish(self):
        return self.count * self.tread

    def add_to(self, spec):
        for i in range(self.count):
            height = (i + 1) * self.rise
            width = self.tread if i + 1 < self.count else self.tread + 0.60
            spec.worldbody.add_geom(
                name=f"tread_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[width / 2, self.half_width, height / 2],
                pos=[self.tread * i + width / 2, 0, height / 2],
            )

    def height(self, xy):
        x, y = xy.unbind(-1)
        level = (x / self.tread).floor().add(1).clamp(0, self.count)
        inside = (x < self.finish + 0.60) & (y.abs() <= self.half_width)
        return self.rise * level * inside

    def face(self, x):
        i = (x / self.tread).round().clamp(0, self.count - 1)
        return i * self.tread, (i + 1) * self.rise


class StairGeometry(StepGeometry):
    def contact_context(self, state):
        foot, orient = self.feet(state)
        points = self.sole_points(foot, orient)
        toe = points[..., 0].amax(-1)
        front, crest = self.terrain.face(toe)
        coverage = (
            (self.terrain.height(points[..., :2]) >= crest[..., None] - 0.001)
            .float()
            .mean(-1)
        )
        return torch.cat((toe - front, coverage, foot[..., 2] - crest), -1)

    def front_feasibility(self, points):
        x, y, z = points.unbind(-1)
        front, crest = self.terrain.face(x)
        return self._face_probability(x, y, z, front, crest).amax(-1)

    def _face_probability(self, x, y, z, front, crest):
        near = torch.sigmoid((0.04 - (x - front).abs()) / 0.012)
        below = torch.sigmoid((crest + 0.012 - z) / 0.012)
        above = torch.sigmoid((z - crest + self.terrain.rise + 0.012) / 0.012)
        side = torch.sigmoid((self.terrain.half_width - y.abs()) / 0.02)
        return near * below * above * side

    def swept_front(self, before, after):
        x0, x1 = before[..., 0], after[..., 0]
        front, crest = self.terrain.face(0.5 * (x0 + x1))
        dx = x1 - x0
        fraction = ((front - x0) * dx / (dx.square() + 1e-6)).clamp(0, 1)
        x, y, z = (before + fraction[..., None] * (after - before)).unbind(-1)
        return self._face_probability(x, y, z, front, crest).amax(-1)

    def top_feasibility(self, points):
        height = self.terrain.height(points[..., :2])
        gap = points[..., 2] - height
        return (torch.sigmoid((0.035 - gap.abs()) / 0.018) * (height > 0)).amax(-1)


class TreadProgress:
    """Credit a tread after three consecutive loaded substeps on the same foot."""

    def __init__(self, num_envs, count, device):
        self.streak = torch.zeros((num_envs, 2, count), device=device, dtype=torch.long)
        self.touched = torch.zeros((num_envs, count), device=device, dtype=torch.bool)
        self.ordered = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.first_contact_tick = self.ordered.new_full((num_envs,), -1)
        self.first_support_tick = self.first_contact_tick.clone()
        self.before_contact = torch.zeros((num_envs, 7), device=device)
        self.at_support = torch.zeros_like(self.before_contact)

    def reset(self, rows):
        self.streak[rows] = 0
        self.touched[rows] = False
        self.ordered[rows] = 0
        self.first_contact_tick[rows] = -1
        self.first_support_tick[rows] = -1

    def record(self, top_load, active):
        loaded = (top_load >= 35.0) & active[:, None, None]
        self.streak = torch.where(loaded, self.streak + 1, 0)
        sustained = (self.streak >= 3).any(dim=1)
        self.touched |= sustained
        target = self.ordered.clamp_max(self.touched.shape[1] - 1)
        advances = sustained.gather(1, target[:, None]).squeeze(1)
        self.ordered += advances & (self.ordered < self.touched.shape[1])


class StaircaseG1(FlatG1):
    def __init__(
        self, n, terrain, config, *, terminate_lateral=True, track_treads=False
    ):
        self.tread_progress = None
        super().__init__(n, terrain=terrain, config=config, max_steps=450)
        self.terrain = terrain
        self.joints.linear_actions = True
        self.initial[0] = -0.6
        self.reset()
        d = self.sim.wp_data
        self.contact_ids = wp.array(
            np.arange(d.naconmax, dtype=np.int32), device=self.sim.wp_device
        )
        self.contact_force = wp.zeros(
            d.naconmax, dtype=wp.spatial_vector, device=self.sim.wp_device
        )
        self.contact_range = torch.arange(d.naconmax, device=self.device)
        foot_ids = [
            self.model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")
        ]
        body = self.model.geom_bodyid
        foot = np.full(self.model.ngeom, -1, np.int64)
        for side, b in enumerate(foot_ids):
            foot[body == b] = side
        self.foot_by_geom = self.qpos.new_tensor(foot, dtype=torch.long)
        self.is_tread = torch.zeros(
            self.model.ngeom, dtype=torch.bool, device=self.device
        )
        self.tread_by_geom = self.foot_by_geom.new_full((self.model.ngeom,), -1)
        for i in range(terrain.count):
            geom_id = self.model.geom(f"tread_{i}").id
            self.is_tread[geom_id] = True
            self.tread_by_geom[geom_id] = i
        self.is_surface = self.is_tread.clone()
        self.is_surface[self.model.geom("ground").id] = True
        self.terminate_lateral = terminate_lateral
        self.lateral_exit = torch.zeros_like(self.steps, dtype=torch.bool)
        if track_treads:
            self.tread_progress = TreadProgress(n, terrain.count, self.device)

    @torch.no_grad()
    def reset(self, ids=None):
        super().reset(ids)
        if self.tread_progress is not None:
            self.tread_progress.reset(slice(None) if ids is None else ids)

    @torch.no_grad()
    def contacts(self, *, by_level=False):
        d = self.sim.wp_data
        mujoco_warp.contact_force(
            self.sim.wp_model, d, self.contact_ids, False, self.contact_force
        )
        ids = wp.to_torch(d.contact.geom).long().clamp(0, self.model.ngeom - 1)
        a, b = ids.unbind(-1)
        forward = self.is_surface[a] & (self.foot_by_geom[b] >= 0)
        reverse = self.is_surface[b] & (self.foot_by_geom[a] >= 0)
        valid = (forward | reverse) & (self.contact_range < wp.to_torch(d.nacon)[0])
        valid &= wp.to_torch(d.contact.efc_address)[:, 0] >= 0
        frame = wp.to_torch(d.contact.frame)
        local = wp.to_torch(self.contact_force)[:, :3]
        sign = torch.where(forward, 1, -1)
        xyz = (frame.mT @ local[:, :, None]).squeeze(-1) * sign[:, None]
        normal = frame[:, 0, :] * sign[:, None]
        world = wp.to_torch(d.contact.worldid).long().clamp(0, self.num_envs - 1)
        side = torch.where(
            forward, self.foot_by_geom[b], self.foot_by_geom[a]
        ).clamp_min(0)
        slots = world * 2 + side
        surface = torch.where(forward, a, b)
        tread = self.is_tread[surface]
        front = valid & tread & (normal[:, 0] < -0.45)
        top = valid & tread & (normal[:, 2] > 0.65)
        force = self.qpos.new_zeros(self.num_envs * 2, 3)
        force.index_add_(0, slots, torch.where(valid[:, None], xyz, 0.0))
        riser = self.qpos.new_zeros(self.num_envs * 2)
        riser.scatter_reduce_(
            0, slots, torch.where(front, local[:, 0], 0.0), reduce="amax"
        )
        load = self.qpos.new_zeros(self.num_envs * 2)
        load.index_add_(0, slots, torch.where(top, xyz[:, 2].clamp_min(0), 0.0))
        totals = force.view(-1, 2, 3), riser.view(-1, 2), load.view(-1, 2)
        if not by_level:
            return totals
        count = self.terrain.count
        level_slots = slots * count + self.tread_by_geom[surface].clamp_min(0)
        shape = (self.num_envs, 2, count)
        peak = self.qpos.new_zeros(shape)
        peak.flatten().scatter_reduce_(
            0, level_slots, torch.where(front, local[:, 0], 0.0), reduce="amax"
        )
        contact_z = self.qpos.new_full(shape, torch.inf)
        contact_z.flatten().scatter_reduce_(
            0,
            level_slots,
            torch.where(
                front & (local[:, 0] >= 25), wp.to_torch(d.contact.pos)[:, 2], torch.inf
            ),
            reduce="amin",
        )
        top_load = self.qpos.new_zeros(shape)
        top_load.flatten().index_add_(
            0, level_slots, torch.where(top, xyz[:, 2].clamp_min(0), 0.0)
        )
        stance = self.qpos.new_zeros(self.num_envs * 2)
        stance.index_add_(
            0,
            slots,
            torch.where(valid & (normal[:, 2] > 0.65), xyz[:, 2].clamp_min(0), 0.0),
        )
        return totals, (peak, contact_z, top_load, stance.view(-1, 2))

    @torch.no_grad()
    def step(self, actions):
        targets = self.joints.targets(actions)
        self.ctrl.copy_(self.joints.controls(targets))
        fallen = torch.zeros_like(self.steps, dtype=torch.bool)
        self.lateral_exit.zero_()
        force = self.qpos.new_zeros(self.num_envs, 2, 3)
        riser = self.qpos.new_zeros(self.num_envs, 2)
        load = torch.zeros_like(riser)
        with self._stream():
            for substep in range(CONTROL_DECIMATION):
                progress = self.tread_progress
                if progress is not None:
                    preceding_pose = self.qpos[:, :7].clone()
                self.sim.step()
                if progress is None:
                    current, hit, support = self.contacts()
                else:
                    (current, hit, support), (_, _, level_load, _) = self.contacts(
                        by_level=True
                    )
                    active = ~(fallen | self.lateral_exit)
                    contact = (hit >= 25).any(1) | (level_load >= 35).any((1, 2))
                    first_contact = active & contact & (progress.first_contact_tick < 0)
                    tick = self.steps * CONTROL_DECIMATION + substep
                    progress.first_contact_tick = torch.where(
                        first_contact, tick, progress.first_contact_tick
                    )
                    progress.before_contact = torch.where(
                        first_contact[:, None], preceding_pose, progress.before_contact
                    )
                force += current / CONTROL_DECIMATION
                riser = torch.maximum(riser, hit)
                load += support / CONTROL_DECIMATION
                h = self.terrain.height(self.qpos[:, :2])
                upright = 1 - 2 * self.qpos[:, 4:6].square().sum(-1)
                if self.terminate_lateral:
                    self.lateral_exit |= ~fallen & (
                        self.qpos[:, 1].abs() > self.terrain.half_width
                    )
                fallen |= ~self.lateral_exit & (
                    (self.qpos[:, 2] - h < 0.43) | (upright < 0.65)
                )
                if progress is not None:
                    progress.record(level_load, ~(fallen | self.lateral_exit))
                    first_support = (progress.ordered >= 1) & (
                        progress.first_support_tick < 0
                    )
                    progress.first_support_tick = torch.where(
                        first_support, tick + 1, progress.first_support_tick
                    )
                    progress.at_support = torch.where(
                        first_support[:, None], self.qpos[:, :7], progress.at_support
                    )
        self.steps += 1
        done = (self.steps >= self.max_steps) | (
            self.qpos[:, 0] >= self.terrain.finish + 0.15
        )
        event = torch.stack((riser >= 25, load >= 35), 1)
        return (
            self.state(),
            targets,
            fallen,
            done & ~(fallen | self.lateral_exit),
            force,
            event,
        )
