"""Causal motion-conditioned terrain attention and physical future supervision."""

import torch
from torch import nn

from research_a.models.rollout import heading, unpack
from research_a.online.btp import STEPS, TOKEN

# Each future slot describes both feet in today's heading frame: dx, dy, dz, load.
PLAN = len(STEPS) * 2 * 4
ACTOR_INPUT = 299 + 50 + PLAN


class SupportForecast(nn.Module):
    """Use foot windows and recent load transfer to query all visible future times."""

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(
            nn.Linear(349, 96), nn.ELU(), nn.Linear(96, len(STEPS) * 32)
        )
        self.tokens = nn.Sequential(nn.Linear(TOKEN, 48), nn.ELU(), nn.Linear(48, 64))
        self.readout = nn.Sequential(nn.Linear(64, 48), nn.ELU(), nn.Linear(48, 8))

    def forward(self, joint):
        # joint_input order: normalized proprioception + foot windows, BTP, history
        prefix = torch.cat((joint[:, :299], joint[:, 374:]), -1)
        q = self.query(prefix).reshape(-1, len(STEPS), 32)
        corridor = joint[:, 299:374].reshape(-1, len(STEPS), TOKEN)
        confidence = corridor[..., 10:].clamp(0, 1)
        tokens = torch.cat(
            (corridor[..., :5], corridor[..., 5:10] * confidence, confidence), -1
        )
        key, value = self.tokens(tokens).chunk(2, -1)
        # An empty map has zero context, including when all rows are masked.
        visible = confidence.amax(-1) > 0
        score = (q @ key.mT) * (32**-0.5)
        weight = score.masked_fill(~visible[:, None], -1e4).softmax(-1)
        context = weight @ (value * visible[..., None])
        forecast = self.readout(torch.cat((q, context), -1)).reshape(
            -1, len(STEPS), 2, 4
        )
        return torch.cat((prefix, forecast.flatten(1)), -1)


@torch.no_grad()
def physical_targets(replay, batch, geo):
    """Match the recorded decision to successors. No future state enters the Actor."""
    d = replay.data
    tick, env = batch["start"], batch["env"]
    first = tick % replay.capacity
    ends = torch.tensor(STEPS, device=tick.device) - 1
    at = tick[:, None] + ends
    row = env[:, None]
    slot = at % replay.capacity
    valid = (tick[:, None] >= replay.oldest) & (at < replay.count)
    valid &= d["episode"][first, env, None] == d["episode"][slot, row]
    valid &= ~(d["fallen"][slot, row] | d["timeout"][slot, row])
    if "impulse_velocity" in d:
        window = (
            tick[:, None] + torch.arange(STEPS[-1], device=tick.device)
        ) % replay.capacity
        hidden = d["impulse_velocity"][window, row].ne(0).any(-1)
        hidden[:, 0] = False
        valid &= hidden.cumsum(1)[:, ends] == 0
    safe = torch.where(valid, slot, first[:, None])
    start = unpack(d["state"][first, env])
    feet = geo.feet(unpack(d["next_state"][safe, row].flatten(0, 1)))[0]
    rel = (
        feet.reshape(len(tick), -1, 3) - geo.feet(start)[0].repeat(1, len(STEPS), 1)
    ) @ heading(start[1])
    load = d["foot_force"][safe, row, :, 2].clamp(0, 1500) / 350.0
    target = torch.cat((rel.reshape(len(tick), len(STEPS), 2, 3), load[..., None]), -1)
    return {
        "future_target": target,
        "future_valid": valid,
        "observed_scan": d["terrain_observation"][first, env],
    }


def forecast_loss(actor, batch):
    from research_a.online.m8 import joint_input

    scan = batch["observed_scan"]
    base = actor.encode(
        batch["history"], batch["history_mask"], batch["command"][:, 0], scan[:, :200]
    )
    x = joint_input(base, scan[:, 200:], batch["motion"])
    pred = actor.btp_head(x)[:, -PLAN:].reshape_as(batch["future_target"])
    valid = batch["future_valid"]
    error = nn.functional.smooth_l1_loss(
        pred, batch["future_target"], reduction="none", beta=0.1
    )
    return (error.mean((-1, -2)) * valid).sum() / valid.sum().clamp_min(1)
