"""Pre-action prediction of each foot's next touchdown in pelvis heading coordinates."""

import torch
from torch import nn

from research_a.models.rollout import mv


def foothold_input(state, command):
    _, rotation, q, velocity, omega, dq = state
    return torch.cat(
        (mv(rotation.mT, velocity), omega, -rotation[:, 2], command, q, dq), dim=-1
    )


class FootholdPredictor(nn.Module):
    def __init__(self):
        super().__init__()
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
        return self.net((inputs - self.mean) / self.scale).reshape(-1, 2, 2)
