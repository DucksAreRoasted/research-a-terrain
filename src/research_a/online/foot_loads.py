"""Optional per-substep regional ground loads for physical evaluation only."""

import mujoco_warp as mjw
import torch
import warp as wp

from research_a.robots.g1 import CONTROL_DECIMATION, FEET_NAMES


class FootLoads:
    def __init__(self, env, *, top_geoms=None):
        self.top_geoms = top_geoms
        self.env = env
        self.data = d = env.sim.wp_data
        device = env.device
        self.geom_body = torch.as_tensor(
            env.model.geom_bodyid.copy(), device=device
        ).long()
        sites = [env.model.site(name) for name in FEET_NAMES]
        self.bodies = torch.tensor([int(s.bodyid[0]) for s in sites], device=device)
        self.center = torch.tensor([float(s.pos[0]) for s in sites], device=device)
        self.side = torch.full((env.model.nbody,), -1, device=device, dtype=torch.long)
        self.side[self.bodies] = torch.arange(2, device=device)
        size = d.contact.pos.shape[0]
        self.ids = torch.arange(size, device=device, dtype=torch.int32)
        self.forces = torch.zeros(size, 6, device=device)
        self.output = torch.zeros(env.num_envs, CONTROL_DECIMATION, 2, 4, device=device)
        self.root = torch.as_tensor(env.model.body_rootid.copy(), device=device).long()
        self.slip = torch.zeros(env.num_envs, CONTROL_DECIMATION, 2, device=device)
        self.wp_ids = wp.from_torch(self.ids)
        self.wp_forces = wp.from_torch(self.forces, dtype=wp.spatial_vector)

    def __call__(self, tick):
        d = self.data
        mjw.contact_force(self.env.sim.wp_model, d, self.wp_ids, True, self.wp_forces)
        geom = wp.to_torch(d.contact.geom).long()
        bodies = self.geom_body[geom.clamp(0, len(self.geom_body) - 1)]
        world = wp.to_torch(d.contact.worldid).long().clamp(0, self.env.num_envs - 1)
        second = bodies[:, 0] == 0
        side = self.side[torch.where(second, bodies[:, 1], bodies[:, 0])]
        valid = (
            (self.ids < wp.to_torch(d.nacon)[0])
            & (side >= 0)
            & (second | (bodies[:, 1] == 0))
        )
        if self.top_geoms is not None:
            # Keep only upward-facing contacts on each world's selected obstacle.
            ground = torch.where(second, geom[:, 0], geom[:, 1])
            nz = wp.to_torch(d.contact.frame).reshape(-1, 3, 3)[:, 0, 2]
            valid &= (ground == self.top_geoms[world]) & (
                torch.where(second, nz, -nz) >= 0.9
            )
        side = side.clamp_min(0)
        body = self.bodies[side]
        delta = wp.to_torch(d.contact.pos) - wp.to_torch(d.xpos)[world, body]
        axis = wp.to_torch(d.xmat).reshape(self.env.num_envs, -1, 3, 3)[
            world, body, :, 0
        ]
        x = (delta * axis).sum(-1) - self.center[side]
        # Rear, middle and front thirds of the nominal 20 cm sole.
        zone = (x >= -1 / 30).long() + (x >= 1 / 30).long()
        wall = wp.to_torch(d.contact.frame).reshape(-1, 3, 3)[:, 0, 2].abs() < 0.5
        zone = torch.where(wall, 3, zone)
        fz = torch.where(second, self.forces[:, 2], -self.forces[:, 2])
        out = self.output.new_zeros(self.env.num_envs * 8)
        out.scatter_add_(0, 8 * world + 4 * side + zone, torch.where(valid, fz, 0.0))
        self.output[:, tick] = out.view(-1, 2, 4)
        # World is static. Evaluate rigid velocity at each contact, removing
        # normal motion so rolling about a stationary contact is not sliding.
        com = wp.to_torch(d.subtree_com)[world, self.root[body]]
        twist = wp.to_torch(d.cvel)[world, body]
        arm = wp.to_torch(d.contact.pos) - com
        velocity = twist[:, 3:] + torch.linalg.cross(twist[:, :3], arm)
        normal = wp.to_torch(d.contact.frame).reshape(-1, 3, 3)[:, 0]
        tangent = velocity - (velocity * normal).sum(-1, keepdim=True) * normal
        speed = torch.linalg.vector_norm(tangent, dim=-1)
        weight = torch.where(valid & ~wall, fz.clamp_min(0), 0.0)
        sums = out.new_zeros(self.env.num_envs * 2, 2)
        sums.index_add_(
            0,
            2 * world + side,
            torch.stack((weight, torch.where(weight > 0, weight * speed, 0.0)), 1),
        )
        self.slip[:, tick] = (sums[:, 1] / sums[:, 0].clamp_min(1e-8)).view(-1, 2)
