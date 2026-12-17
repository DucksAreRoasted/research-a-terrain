"""Causal five-frame observations for the two recovery decisions."""

import torch
from torch import nn

from research_a.online.recovery_student import PulseController


def movement(dq, load, previous):
    """Joint velocity at t, support measured during t-1 and its backward difference."""
    force = load.clamp(0, 1500)
    return torch.cat(
        (
            dq[..., :6] - dq[..., 6:12],
            force / 350,
            (force - previous.clamp(0, 1500)) / 350,
        ),
        -1,
    )


class History:
    def __init__(self, n, device):
        self.buffer = torch.zeros(n, 5, 10, device=device)
        self.prev = torch.zeros(n, 2, device=device)

    def push(self, dq, load):
        # Preserve the history address when a CUDA graph replays this step.
        self.buffer.copy_(
            torch.cat((self.buffer[:, 1:], movement(dq, load, self.prev)[:, None]), 1)
        )
        self.prev.copy_(load)
        return self.buffer.flatten(1)


class SplitHead(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.register_buffer("mean", torch.zeros(427))
        self.register_buffer("scale", torch.ones(427))
        self.net = nn.Sequential(
            nn.Linear(427, 96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, outputs),
        )

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-5, 5))


class SplitPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = SplitHead(1)
        self.direction = SplitHead(8)
        self.register_buffer("threshold", torch.tensor(0.0))

    def forward(self, x):
        risk = self.gate(x)
        scores = self.direction(x)
        # PulseController compares the best intervention to candidate 0.
        return torch.cat(
            (
                torch.zeros_like(risk),
                scores - scores.amax(1, keepdim=True) + risk - self.threshold,
            ),
            1,
        )


class SplitController(PulseController):
    def __init__(self, policy, pulses, n):
        super().__init__(policy, pulses, n, 0.0)
        self.history = History(n, pulses.device)

    def control(self, t, act, active, dq, load, base=None):
        if not t:
            return act
        h = self.history.push(dq, load)
        if t % 5:
            return self.step(t, act, active)
        scores = self.student(torch.cat([base, h], 1))
        return self.step(t, act, active, scores=scores, leg=load.argmin(1))
