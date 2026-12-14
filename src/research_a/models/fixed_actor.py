"""Fixed 261-point observation policy with a bounded residual on the G1 controller."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research_a.models.rollout import heading, mv
from research_a.robots.g1 import PLAYGROUND
from research_a.terrain_query.query import patch_offsets

CENTERS = np.array([[0.34, 0.12], [0.34, -0.12], [0.567, 0.127], [0.567, -0.113]])
POLICY = PLAYGROUND / "experimental/sim2sim/onnx/g1_policy.onnx"


class Controller(nn.Module):
    def __init__(self, m):
        super().__init__()
        import onnx

        graph = onnx.load(str(POLICY)).graph
        weights = {
            w.name: torch.tensor(onnx.numpy_helper.to_array(w))
            for w in graph.initializer
        }
        self.register_buffer("mean", weights[graph.node[0].input[1]])
        self.register_buffer("inv", weights[graph.node[1].input[1]])
        self.register_buffer(
            "neutral",
            torch.tensor(m.keyframe("knees_bent").qpos[7:], dtype=torch.float32),
        )
        self.register_buffer(
            "limits", torch.tensor(m.actuator_ctrlrange[:12], dtype=torch.float32)
        )
        self.register_buffer(
            "offset",
            torch.tensor(
                (CENTERS[:, None] + patch_offsets().reshape(-1, 2)).reshape(-1, 2),
                dtype=torch.float32,
            ),
        )
        for j, n in enumerate(n for n in graph.node if n.op_type == "Gemm"):
            self.register_buffer(f"w{j}", weights[n.input[1]])
            self.register_buffer(f"b{j}", weights[n.input[2]])

    def forward(self, obs):
        x = (obs - self.mean) * self.inv
        for j in range(4):
            x = x @ getattr(self, f"w{j}") + getattr(self, f"b{j}")
            if j < 3:
                x = F.silu(x)
        return self.neutral + 0.5 * x[:, :29].tanh()

    def proprio(self, s, previous, step):
        _, r, q, v, w, dq = s
        phase = (step % 100) * (0.06 * torch.pi)
        c, t = phase.cos(), phase.sin()
        cmd = q.new_tensor([0.55, 0.0, 0.0]).expand(len(q), 3)
        return torch.cat(
            (
                mv(r.mT, v),
                w,
                -r[:, 2],
                cmd,
                q - self.neutral,
                dq,
                2 * (previous - self.neutral),
                torch.stack([c, -c, t, -t], 1),
            ),
            1,
        )


def sample(maps, xy, dz, elapsed):
    """Guarded interpolation. Do not cross invalid, expired or >5 cm edges."""
    pixel = xy * 50 + 40
    pixel = torch.where((pixel - pixel.round()).abs() < 1e-4, pixel.round(), pixel)
    ix, iy = pixel.unbind(-1)
    bounds = (ix >= 0) & (ix <= 120) & (iy >= 0) & (iy <= 80)
    x = ix.floor().long().clamp(0, 119)
    y = iy.floor().long().clamp(0, 79)
    u, v = ix - x, iy - y
    weight = torch.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 2)
    used = weight > 0
    idx = (x * 81 + y).unsqueeze(-1) + x.new_tensor([0, 81, 1, 82])
    z, valid, unc, age = maps.flatten(1, 2)[
        torch.arange(len(maps), device=x.device)[:, None, None], idx
    ].unbind(-1)
    age = age + elapsed
    ok = bounds & ((~used) | ((valid > 0) & (age <= 100) & (age >= 0))).all(-1)
    span = z.masked_fill(~used, -torch.inf).amax(-1) - z.masked_fill(
        ~used, torch.inf
    ).amin(-1)
    ok = ok & (span <= 0.05)
    height = ((weight * z).sum(-1) - dz[:, None] + 0.75) / 0.25
    feat = torch.stack(
        (
            height.clamp(-3, 3),
            ok,
            unc.masked_fill(~used, 0).amax(-1).clamp(0, 0.10) * 10,
            age.masked_fill(~used, 0).amax(-1) / 100,
        ),
        2,
    )
    return torch.where(ok[:, :, None], feat, 0.0)


@torch.no_grad()
def observe(geo, ctrl, s, anchor, maps, elapsed):
    p, r = s[:2]
    origin, axes = anchor
    basis = heading(r)[:, :2, :2]
    foot, rot = geo.feet(s)
    centers = foot + 0.008 * rot[..., 2]
    local = torch.cat((geo.pg, ctrl.offset))
    pelvis = p[:, None, :2] + local @ basis.mT
    legs = centers[:, :, None, :2] + geo.sg @ heading(rot)[..., :2, :2].mT
    world = torch.cat([pelvis[:, :35], legs.flatten(1, 2), pelvis[:, 35:]], 1)
    xy = (world - origin[:, None, :2]) @ axes
    return sample(maps, xy, p[:, 2] - origin[:, 2], elapsed)


class FixedActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(103, 128), nn.SiLU())
        self.pelvis = nn.Sequential(nn.Linear(140, 64), nn.SiLU())
        self.legs = nn.Sequential(nn.Linear(60, 32), nn.SiLU())
        self.windows = nn.Sequential(nn.Linear(196, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(384, 128), nn.SiLU(), nn.Linear(128, 12))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, obs, z):
        a = self.body(obs)
        b = self.pelvis(z[:, :35].flatten(1))
        c = self.legs(z[:, 35:65].reshape(-1, 2, 60)).flatten(1)
        d = self.windows(z[:, 65:].reshape(-1, 4, 196)).flatten(1)
        return 0.02 * self.head(torch.cat((a, b, c, d), 1)).tanh()


def action(ctrl, actor, obs, features):
    base = ctrl(obs)
    if actor is None:
        return base
    delta = actor(((obs - ctrl.mean) * ctrl.inv).clamp(-5, 5), features)
    lo, hi = ctrl.limits.T
    legs = base[:, :12]
    corrected = torch.where(
        (legs >= lo) & (legs <= hi), (legs + delta).clamp(lo, hi), legs
    )
    return torch.cat((corrected, base[:, 12:]), 1)
