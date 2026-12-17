"""Shared, causal Actor inputs for physics, replay, imagination and deployment."""

import torch
from torch import nn

from research_a.online.recovery_split import movement


def push(h, dq, load):
    last = movement(dq, load, h[:, -1, 6:8] * 350)
    return torch.cat([h[:, 1:], last[:, None]], 1)


def mirror_motion(h, mirror):
    return torch.cat(
        [-h[:, :, :6] * mirror.sign[:6], h[:, :, 6:8].flip(2), h[:, :, 8:].flip(2)], 2
    )


def joint_input(base, corridor, motion):
    h = torch.cat((motion[:, :, :6] * 0.1, motion[:, :, 6:]), 2)
    return torch.cat((base, corridor, h.flatten(1).clamp(-5, 5)), 1)


class Viability(nn.Module):
    """Training-only forecast of continuation under the physical behavior policy."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(424, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x.clamp(-5, 5)).flatten()
