"""A current-observation recovery scorer and delayed, non-overlapping controller."""

import math

import torch
from torch import nn


def features(actor, obs, cmd, scan, load):
    base = actor.encode(obs[:, None], None, cmd, scan[:, :200])
    light = load.argmin(-1, keepdim=True).to(base.dtype)
    return torch.cat((base, scan[:, 200:], load.clamp(0, 1500) / 350, 2 * light - 1), 1)


class RecoveryStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(377))
        self.register_buffer("scale", torch.ones(377))
        self.net = nn.Sequential(
            nn.Linear(377, 96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 9),
        )

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-5, 5))


class PulseController:
    """Decide every 5 ticks; apply the selected pulse only on ticks 8..15."""

    def __init__(self, student, pulses, n, margin):
        self.student = student
        self.pulses = pulses
        self.margin = margin
        self.count = torch.zeros(n, device=pulses.device, dtype=torch.long)
        self.at = torch.full_like(self.count, -1000)
        self.pending = pulses.new_zeros(n, 29)
        self.envelope = torch.sin(
            torch.arange(1, 9, device=pulses.device) * math.pi / 9
        )

    def step(self, t, act, active, *, scores=None, leg=None):
        if scores is not None:
            value, idx = scores.max(1)
            use = (
                active
                & (t - self.at >= 50)
                & (idx != 0)
                & (value - scores[:, 0] > self.margin)
            )
            self.pending.copy_(
                torch.where(use[:, None], self.pulses[leg, idx], self.pending)
            )
            self.at.masked_fill_(use, t)
            self.count.add_(use)
        age = t - self.at - 8
        gain = self.envelope[age.clamp(0, 7)] * ((age >= 0) & (age < 8) & active)
        return act + self.pending * gain[:, None]

    def __call__(self, t, actor, obs, cmd, scan, act, active, e):
        if t < 5 or t % 5:
            return self.step(t, act, active)
        load = e.loads.mean(1)
        scores = self.student(features(actor, obs, cmd, scan, load))
        return self.step(t, act, active, scores=scores, leg=load.argmin(1))
