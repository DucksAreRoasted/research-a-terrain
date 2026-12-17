"""MuJoCo Warp external contact labels in the world frame, per foot."""

import mujoco_warp as mjw
import torch
import warp as wp

from research_a.models.rollout import mv
from research_a.online.foot_loads import FootLoads
from research_a.robots.g1 import CONTROL_DECIMATION, SIM_DT


class ContactLabels(FootLoads):
    """Integrate all contacts about the same step-start site as ContactDynamics."""

    def begin(self, geo, state):
        foot, rot = geo.feet(state)
        self.site = foot + mv(rot, geo.contact_offset - geo.bottom)
        self.samples = foot.new_empty(len(foot), CONTROL_DECIMATION, 2, 6)

    def __call__(self, tick):
        d = self.data
        mjw.contact_force(self.env.sim.wp_model, d, self.wp_ids, True, self.wp_forces)
        b = self.geom_body[
            wp.to_torch(d.contact.geom).long().clamp(0, len(self.geom_body) - 1)
        ]
        w = wp.to_torch(d.contact.worldid).long().clamp(0, self.env.num_envs - 1)
        second = b[:, 0] == 0
        side = self.side[torch.where(second, b[:, 1], b[:, 0])]
        valid = (
            (self.ids < wp.to_torch(d.nacon)[0])
            & (side >= 0)
            & (second | (b[:, 1] == 0))
        )
        side = side.clamp_min(0)
        force, moment = torch.where(second[:, None], self.forces, -self.forces).split(
            3, 1
        )
        offset = wp.to_torch(d.contact.pos) - self.site[w, side]
        vals = torch.cat((force, torch.linalg.cross(offset, force) + moment), 1)
        total = vals.new_zeros(self.env.num_envs * 2, 6)
        total.index_add_(0, 2 * w + side, torch.where(valid[:, None], vals, 0.0))
        self.samples[:, tick] = total.view(-1, 2, 6)

    def integrated(self):
        return self.samples.sum(1) * SIM_DT
