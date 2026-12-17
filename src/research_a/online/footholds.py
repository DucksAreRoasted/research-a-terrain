"""Pre-action foothold prediction and supervision from physical replay."""

import torch
from torch import nn
from torch.nn.functional import huber_loss

from research_a.models.rollout import heading, mv, unpack
from research_a.online.normalization import RunningNorm


def foothold_input(state, command):
    _, rotation, q, velocity, omega, dq = state
    return torch.cat(
        (mv(rotation.mT, velocity), omega, -rotation[:, 2], command, q, dq), dim=-1
    )


class FootholdPredictor(nn.Module):
    def __init__(self, *, online=False):
        super().__init__()
        self.norm = RunningNorm(70) if online else None
        if not online:
            self.register_buffer("mean", torch.zeros(70))
            self.register_buffer("scale", torch.ones(70))
        self.net = nn.Sequential(
            nn.Linear(70, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 4),
        )

    def forward(self, inputs):
        if self.norm is None:
            normalized = (inputs - self.mean) / self.scale
        else:
            normalized = self.norm(inputs)
        return self.net(normalized).reshape(-1, 2, 2)


@torch.no_grad()
def future_footholds(contacts, ended, positions, rotations, feet, *, horizontal=False):
    """Strictly future foot locations for post-transition states, in root XY."""
    next_foot = torch.zeros_like(feet[0])
    next_valid = torch.zeros_like(contacts[0])
    stance_foot = torch.zeros_like(next_foot)
    stance_valid = torch.zeros_like(next_valid)
    later_air = torch.zeros_like(next_valid)
    labels = torch.empty_like(feet)
    valid = torch.empty_like(contacts)
    for index in range(len(feet) - 1, -1, -1):
        keep = ~ended[index, :, None]
        next_valid &= keep
        stance_valid &= keep
        later_air &= keep
        contact = contacts[index]
        lift = contact & later_air
        stance_foot = torch.where(lift[..., None], next_foot, stance_foot)
        stance_valid = torch.where(lift, next_valid, stance_valid)
        next_foot = torch.where(contact[..., None], feet[index], next_foot)
        next_valid |= contact
        labels[index] = torch.where(contact[..., None], stance_foot, next_foot)
        valid[index] = torch.where(contact, stance_valid, next_valid)
        later_air = ~contact
    if horizontal:
        rotations = heading(rotations)
    root = (labels - positions[..., None, :]) @ rotations
    return root[..., :2], valid.all(-1)


class OnlineFootholdTrainer:
    def __init__(self, predictor, *, horizontal=False):
        self.horizontal = horizontal
        self.predictor = predictor.requires_grad_(True)
        self.optimizer = torch.optim.Adam(predictor.parameters(), lr=1e-3)
        self.starts = None

    @torch.no_grad()
    def refresh(self, replay, geometry):
        ticks = torch.arange(replay.oldest, replay.count, device=replay.device)
        rows = ticks % replay.capacity
        data = replay.data
        states = data["next_state"][rows]
        feet = torch.cat([
            geometry.feet(unpack(chunk.flatten(0, 1)))[0]
            for chunk in states.split(50)
        ]).reshape(len(rows), replay.num_envs, 2, 3)
        positions = states[..., :3]
        rotations = unpack(states.flatten(0, 1))[1].reshape(len(rows), replay.num_envs, 3, 3)
        ended = data["fallen"][rows] | data["timeout"][rows]
        if "impulse_velocity" in data:
            ended[:-1] |= data["impulse_velocity"][rows[1:]].ne(0).any(-1)
        labels, valid = future_footholds(
            data["fpm_contact"][rows],
            ended,
            positions,
            rotations,
            feet, horizontal=self.horizontal,
        )
        # Use the next row's pre-action observation, which continues this state.
        eligible = valid[:-1] & (data["step"][rows[1:]] > 0)
        age, self.envs = eligible.nonzero(as_tuple=True)
        self.starts = ticks[age]
        self.labels = labels[age, self.envs]

    def update(self, replay, batch_size, steps, generator):
        alive = (self.starts >= replay.oldest).nonzero().flatten()
        if not len(alive):
            return None
        data = replay.data
        for _ in range(steps):
            ids = alive[torch.randint(
                len(alive), (batch_size,), device=replay.device, generator=generator
            )]
            rows = (self.starts[ids] + 1) % replay.capacity
            envs = self.envs[ids]
            x = foothold_input(unpack(data["state"][rows, envs]), data["command"][rows, envs])
            self.predictor.norm.update(x)
            loss = huber_loss(self.predictor(x), self.labels[ids], delta=0.01)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        return loss.detach()
