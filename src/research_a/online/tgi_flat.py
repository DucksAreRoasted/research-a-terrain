"""TGI 3772044 flat-plane reward in Research A's state and action conventions."""

import math
import re

import torch

from research_a.models.rollout import expmap, mv
from research_a.perception.observations import SOLE_GRID
from research_a.robots.g1 import CONTROL_DT


def update_commands(command, heading_target, state, steps, generator):
    """Sample at reset and every 10 s. Track yaw with a bounded heading controller."""
    ids = (steps % round(10 / CONTROL_DT) == 0).nonzero().flatten()
    if ids.numel():
        u = torch.rand(len(ids), 5, device=command.device, generator=generator)
        xy = torch.stack((2 * u[:, 0] - 1, u[:, 1] - 0.5), -1)
        stand = u[:, 3] < 0.02
        turn = u[:, 4] < 0.02
        command[ids, :2] = xy.masked_fill((stand | turn)[:, None], 0)
        heading_target[ids] = ((2 * u[:, 2] - 1) * math.pi).masked_fill(stand, 0)
    w, x, y, z = state[:, 3:7].unbind(1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    delta = heading_target - yaw
    rate = 0.5 * torch.atan2(delta.sin(), delta.cos())
    command[:, 2] = rate.clamp(-1, 1).masked_fill(heading_target == 0, 0)


def foot_terms(command, contact, velocity, gap, unsupported=None, edge=None, *, terms=None):
    speed = command[:, :2].norm(dim=1) + command[:, 2].abs()
    left, right = contact.unbind(1)
    gait = left * (1 - right) + right * (1 - left) - 2 * (1 - left) * (1 - right)
    slip = (velocity.square().sum(-1) * contact).sum(1)
    clear = ((0.1 - gap.amin(-1)).relu() * velocity.norm(dim=-1)).sum(1)
    flat = (gap - gap.mean(-1, keepdim=True)).clamp(-0.05, 0.05).square().mean(-1)
    # On infinite flat ground the edge and missing-field terms vanish. The
    # smooth 3 cm height threshold still contributes sigmoid(-3) per stance foot.
    missing = 1 / (1 + math.exp(3)) if unsupported is None else unsupported
    edge_cost = 0 if edge is None else 0.5 * edge
    support = (contact * (3 * missing + edge_cost + 300 * flat)).sum(1)
    if terms is not None:
        terms.update(gait=.25*gait*(speed>.2), clearance=-2*clear*(speed>.05),
                     slip=-.1*slip*(speed>.05), standing=-(1-contact).sum(1)*(speed<.05),
                     support=-support)
    return (
        0.25 * gait * (speed > 0.2)
        - (2 * clear + 0.1 * slip) * (speed > 0.05)
        - (1 - contact).sum(1) * (speed < 0.05)
        - support
    )


class FlatReward:
    def __init__(self, geo, joints, *, impact=False):
        self.impact = impact
        self.geo = geo
        self.default = joints.default
        self.grid = self.default.new_tensor(SOLE_GRID).reshape(-1, 2)
        self.axes = torch.eye(3, device=self.default.device)[[2, 0, 1]]
        if joints.names[12:15] != (
            "waist_yaw_joint",
            "waist_roll_joint",
            "waist_pitch_joint",
        ):
            raise ValueError("Unexpected waist layout")
        weights = [
            (r"waist.*|.*_hip_(roll|yaw)_joint", 1.0),
            (r".*_(shoulder_.*|elbow|wrist_.*)_joint", 0.1),
            (r".*_shoulder_(roll|yaw)_joint", 1.0),
        ]
        self.dev = self.default.new_tensor(
            [sum(w for pat, w in weights if re.fullmatch(pat, n)) for n in joints.names]
        )
        margin = 0.05 * (joints.upper - joints.lower)
        self.lo, self.hi = joints.lower + margin, joints.upper - margin

    def foot_motion(self, state):
        """World velocity via the revolute leg Jacobian, including base twist."""
        p, r, q, v, w, dq = state
        g = self.geo
        rot = g.rest @ expmap(q[:, :12].reshape(-1, 2, 6, 1) * g.axis)
        pos, orient = p[:, None], r[:, None]
        origins, axes = [], []
        for j in range(6):
            pos = pos + mv(orient, g.pos[:, j])
            orient = orient @ rot[:, :, j]
            origins.append(pos)
            axes.append(mv(orient, g.axis[:, j]))
        foot = pos + mv(orient, g.bottom)
        vel = v[:, None] + torch.linalg.cross(mv(r, w)[:, None], foot - p[:, None])
        jac = torch.linalg.cross(
            torch.stack(axes, 2), foot[:, :, None] - torch.stack(origins, 2)
        )
        vel = vel + (jac * dq[:, :12].reshape(-1, 2, 6, 1)).sum(2)
        gap = foot[:, :, 2:3] + orient[:, :, 2, :2] @ self.grid.T
        angular = mv(r, w)[:, None] + (
            torch.stack(axes, 2) * dq[:, :12].reshape(-1, 2, 6, 1)
        ).sum(2)
        return foot, orient, vel, angular, gap

    def feet(self, state):
        _, _, vel, _, gap = self.foot_motion(state)
        return vel[:, :, :2], gap

    def __call__(
        self, state, cmd, contact, target, previous, forces=None, terrain=None, *, terms=None, motion=None
    ):
        _, r, q, v, w, dq = state
        body = mv(r.mT, v)
        vel, gap = self.feet(state) if motion is None else (motion[2][..., :2], motion[4])
        unsupported = edge = None
        if terrain is not None:
            heights, unsupported, edge = terrain
            gap = gap - heights
        yaw, roll, pitch = expmap(q[:, 12:15, None] * self.axes).unbind(1)
        gravity = (r @ yaw @ roll @ pitch)[:, 2, :]
        speed = cmd[:, :2].norm(dim=1)
        stand = speed + cmd[:, 2].abs() < 0.05
        diff = q - self.default
        score = (
            2 * torch.exp(-(body[:, :2] - cmd[:, :2]).square().sum(1) / 0.25)
            + 2 * torch.exp(-(w[:, 2] - cmd[:, 2]).square() / 0.5)
            + 0.25 * torch.exp(-gravity[:, :2].square().sum(1) / 0.2)
            + 2.5 * torch.exp(-(diff / 0.05).square().mean(1)) * stand
            - ((q - self.hi).relu() + (self.lo - q).relu()).sum(1)
            - 0.1 * ((target - previous) / 0.25).square().sum(1)
            - 0.5 * body[:, 2].square()
            - 0.05 * (w[:, :2].square() + mv(r, w)[:, :2].square()).sum(1)
            - (diff.abs() * self.dev).sum(1)
            - 4
            * ((body[:, :2].square().sum(1) + 1e-6).sqrt() - speed - 0.1)
            .relu()
            .square()
            - 20 * gravity[:, 1].square()
            - (w[:, 0] + dq[:, 13]).square()
            + foot_terms(cmd, contact, vel, gap, unsupported, edge, terms=terms)
        )
        if self.impact:
            if forces is None:
                raise ValueError("Impact reward requires per-foot force labels")
            score = score - (forces.norm(dim=-1) - 450).relu().sum(-1) / 100
        if terms is not None:
            terms.update(
                speed=2*torch.exp(-(body[:,:2]-cmd[:,:2]).square().sum(1)/.25),
                turn=2*torch.exp(-(w[:,2]-cmd[:,2]).square()/.5),
                action_change=-.1*((target-previous)/.25).square().sum(1),
                impact=-(forces.norm(dim=-1)-450).relu().sum(-1)/100 if self.impact else torch.zeros_like(score),
            )
            terms["posture_and_other_motion"]=score-sum(terms.values())
            for key in terms:
                terms[key]=terms[key]*CONTROL_DT
        return score * CONTROL_DT
