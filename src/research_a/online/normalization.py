"""Five-frame normalization. Replay always stores unscaled physical quantities."""

import torch
from torch import nn

from research_a.online.replay import FRAME, HISTORY


class RunningNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, self.mean.numel())
        if not len(x):
            return
        var, mean = torch.var_mean(x, dim=0, correction=0)
        n = (self.count < 200_000_000).long() * len(x)
        total = self.count + n
        ratio = n.float() / total
        delta = mean - self.mean
        self.var.lerp_(var, ratio).add_(delta.square() * ratio * (1 - ratio))
        self.mean.add_(delta * ratio)
        self.count.copy_(total)

    def forward(self, x):
        return (x - self.mean) * torch.rsqrt(self.var + 1e-4)


class HistoryNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.frames = RunningNorm(FRAME)
        self.commands = RunningNorm(3)
        scale = torch.ones(FRAME)
        scale[6:9] = 0.2
        scale[38:67] = 0.05
        self.register_buffer("scale", scale)

    @torch.no_grad()
    def observe(self, frame, command):
        self.frames.update(frame * self.scale)
        self.commands.update(command)

    def forward(self, h, mask, command):
        x = self.frames(h * self.scale).masked_fill(~mask.bool().unsqueeze(-1), 0)
        return torch.cat((x.flatten(-2), mask.to(x.dtype), self.commands(command)), -1)


class NormalizedCritic(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.norm = HistoryNorm()
        self.net = net

    @staticmethod
    def split(x):
        history, mask, cmd = x.split([HISTORY * FRAME, HISTORY, 3], dim=-1)
        return history.unflatten(-1, (HISTORY, FRAME)), mask, cmd

    def observe(self, x):
        h, mask, cmd = self.split(x)
        self.norm.observe(h[mask.bool()], cmd)

    def forward(self, x):
        return self.net(self.norm(*self.split(x)))
