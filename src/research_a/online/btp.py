"""Time-indexed pelvis travel and causal PSTM corridor for the G1 policy."""

import torch
from torch import nn

from research_a.models.rollout import heading, unpack
from research_a.online.footholds import foothold_input
from research_a.online.normalization import RunningNorm

STEPS = (8, 16, 32, 48, 64)
# Each token: time, relative xyz, yaw, five clearance errors, five visibility bits.
TOKEN = 15
WIDTH = len(STEPS) * TOKEN


class BodyTrajectory(nn.Module):
    """Predict physical pelvis displacement in the current heading frame."""

    def __init__(self):
        super().__init__()
        self.norm = RunningNorm(70)
        self.net = nn.Sequential(
            nn.Linear(70, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, len(STEPS) * 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("time", torch.tensor(STEPS, dtype=torch.float32) * 0.02)
        self.register_buffer("lateral", torch.tensor([-0.24, -0.12, 0.0, 0.12, 0.24]))

    def forward(self, x, cmd):
        residual = self.net(self.norm(x).clamp(-6, 6)).view(-1, len(STEPS), 4)
        # A constant-command prior also works before there is any valid replay.
        base = torch.cat((cmd[:, :2], torch.zeros_like(cmd[:, :1]), cmd[:, 2:]), 1)
        return base[:, None] * self.time[:, None] + residual

    @torch.no_grad()
    def corridor(self, state, cmd, surfaces, refs, *, inputs=None, heading_xy=None, ages=None):
        pos, rot = state[:2]
        traj = self(foothold_input(state, cmd) if inputs is None else inputs, cmd)
        yaw = traj[..., 3]
        normal = torch.stack((-yaw.sin(), yaw.cos()), -1)
        local = traj[:, :, None, :2] + normal[:, :, None] * self.lateral[:, None]
        if heading_xy is None:
            heading_xy = heading(rot)[:, :2, :2]
        xy = pos[:, None, :2] + local.flatten(1, 2) @ heading_xy.mT
        z, source = surfaces.read(refs, xy.contiguous())
        z = z.view(len(pos), len(STEPS), -1)
        seen = z.isfinite()
        # Relative clearance, not an absolute world-height channel. Mask unknown cells.
        gap = pos[:, None, 2:3] + traj[:, :, 2:3] - z
        feature = torch.where(seen, ((gap - 0.75) * 5).clamp(-4, 4), 0.0)
        time = self.time[None, :, None].expand(len(pos), -1, 1)
        confidence = seen.float()
        if ages is not None:
            from research_a.online.gpu_course_depth import memory_confidence
            confidence = memory_confidence(source, ages).view_as(z)
        return torch.cat((time, traj, feature, confidence), -1).flatten(1)


def mirror_corridor(scan):
    t = scan.reshape(-1, len(STEPS), TOKEN)
    return torch.cat(
        (
            t[..., :2],
            -t[..., 2:3],
            t[..., 3:4],
            -t[..., 4:5],
            t[..., 5:10].flip(-1),
            t[..., 10:].flip(-1),
        ),
        -1,
    ).flatten(1)


@torch.no_grad()
def labels(replay, ticks, envs):
    """Mask each horizon independently at resets, terminal frames and hidden pushes."""
    d = replay.data
    device = ticks.device
    ends = torch.tensor(STEPS, device=device) - 1
    first = ticks % replay.capacity
    last = (ticks[:, None] + ends) % replay.capacity
    rows = envs[:, None]
    state = unpack(d["state"][first, envs])
    cmd = d["command"][first, envs]
    valid = (ticks[:, None] >= replay.oldest) & (ticks[:, None] + ends < replay.count)
    valid &= d["episode"][first, envs, None] == d["episode"][last, rows]
    valid &= ~(d["fallen"][last, rows] | d["timeout"][last, rows])
    if "impulse_velocity" in d:
        slots = (
            ticks[:, None] + torch.arange(STEPS[-1], device=device)
        ) % replay.capacity
        pushed = d["impulse_velocity"][slots, rows].ne(0).any(-1)
        pushed[:, 0] = False
        valid &= pushed.cumsum(1)[:, ends] == 0
    # Only fetch populated slots, even before the replay ring is full.
    end = unpack(
        d["next_state"][torch.where(valid, last, first[:, None]), rows].flatten(0, 1)
    )
    basis = heading(state[1])
    delta = (end[0].view(len(ticks), -1, 3) - state[0][:, None]) @ basis
    future = heading(end[1]).view(len(ticks), -1, 3, 3)
    rotation = basis[:, None].mT @ future
    yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    target = torch.cat((delta, yaw[..., None]), -1)
    return foothold_input(state, cmd), cmd, target, valid


class BodyTrainer:
    def __init__(self, model, seed):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        self.rng = torch.Generator(device=model.time.device).manual_seed(seed)

    def update(self, replay, batch):
        if replay.count - replay.oldest < STEPS[-1]:
            return {}

        def draw(low, high):
            return torch.randint(
                low, high, (batch,), generator=self.rng, device=replay.device
            )

        ticks = draw(replay.oldest, replay.count - STEPS[-1] + 1)
        x, cmd, target, valid = labels(replay, ticks, draw(0, replay.num_envs))
        if not valid.any():
            return {"btp_valid": 0.0}
        self.model.norm.update(x)
        diff = self.model(x, cmd) - target
        yaw = diff[..., 3]
        diff = torch.cat(
            (diff[..., :3], torch.atan2(yaw.sin(), yaw.cos())[..., None]), -1
        )
        masked = torch.where(valid[..., None], diff, 0.0)
        loss = nn.functional.smooth_l1_loss(
            masked, torch.zeros_like(masked), beta=0.05, reduction="sum"
        ) / (4 * valid.sum())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        errors = masked.detach()[..., :2].norm(dim=-1).sum(0) / valid.sum(0).clamp_min(
            1
        )
        return {
            "btp_loss": loss.item(),
            "btp_valid": valid.float().mean().item(),
            "btp_valid_counts": valid.sum(0).tolist(),
            "btp_xy_error_m": [
                v if n else None
                for v, n in zip(errors.tolist(), valid.sum(0).tolist(), strict=True)
            ],
        }
