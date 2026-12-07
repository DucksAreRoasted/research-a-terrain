"""One-step G1 baseline. Inputs and outputs use WorldModelIO physical units."""

import torch
from torch import nn


class DynamicsMLP(nn.Module):
    def __init__(self):
        super().__init__()
        for name, width in (
            ("x_mean", 264),
            ("x_scale", 264),
            ("y_mean", 70),
            ("y_scale", 70),
        ):
            self.register_buffer(
                name, torch.full((width,), float(name.endswith("scale")))
            )
        self.net = nn.Sequential(
            nn.Linear(264, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 72),
        )

    @torch.no_grad()
    def fit_scales(self, x, y):
        for v, mean, scale in (
            (x, self.x_mean, self.x_scale),
            (y[:, :70], self.y_mean, self.y_scale),
        ):
            mean.copy_(v.mean(0))
            scale.copy_(v.std(0, correction=0).clamp_min(1e-4))
        self.x_mean[196:] = 0
        self.x_scale[196:] = 1

    def forward(self, x):
        out = self.net((x - self.x_mean) / self.x_scale)
        return torch.cat(
            (out[..., :70] * self.y_scale + self.y_mean, out[..., 70:]), dim=-1
        )
