"""M7.2. Causal support prediction trained from censored physical replay."""

import torch
from torch.nn import functional as F

HORIZON = 72
# Left/right load shares and onset of sustained left/right support.
CHANNELS = 4


@torch.no_grad()
def future_labels(replay, batch):
    """Use only published same-episode data, censoring from the first push."""
    start = batch["start"][:, None]
    env = batch["env"][:, None]
    t = torch.arange(HORIZON, device=start.device)
    tick = start + t
    slot = tick % replay.capacity
    d = replay.data
    valid = (tick < replay.count) & (replay.generation[slot] == tick)
    valid &= d["episode"][slot, env] == d["episode"][start % replay.capacity, env]
    if "impulse_velocity" in d:
        valid &= (t == 0) | (d["impulse_velocity"][slot, env] == 0).all(-1)
    valid = valid.to(torch.int32).cumprod(1, dtype=torch.int32).bool()
    load = d["foot_force"][slot, env, :, 2].masked_fill(~valid[..., None], 0)
    share = load.clamp_min(0) / load.clamp_min(0).sum(-1, keepdim=True).clamp_min(100.0)
    event = transfers(batch["load_prefix"], load)
    return {"future_share": share, "future_event": event, "future_valid": valid}


def transfers(prefix, load):
    """A new foot must lead for three ticks. Gaps retain the last support."""
    z = torch.cat((prefix, load), 1)
    leads = (z >= 100) & (z > z.flip(-1))
    stable = leads[:, :-2] & leads[:, 1:-1] & leads[:, 2:]
    time = torch.arange(1, stable.shape[1] + 1, device=z.device)[None, :, None]
    last = (stable * time).cummax(1).values
    # A previously established support is necessary to label a switch.
    prior = last[:, 2:-1]
    return stable[:, 3:] & (prior.flip(-1) > prior)


def future_loss(logits, batch):
    """No measured future values are inputs to the prediction head."""
    pred = logits.float().reshape(-1, HORIZON, CHANNELS)
    valid = batch["future_valid"]
    event = batch["future_event"].to(pred.dtype)
    mask = valid[:, 2:].to(pred.dtype)
    weights = 1 + 7 * event
    onset = F.binary_cross_entropy_with_logits(
        pred[:, :-2, 2:], event, reduction="none"
    )
    onset = (onset * weights * mask[..., None]).sum() / (2 * mask.sum()).clamp_min(1)
    # Emphasize the takeover and the next two load-bearing ticks, including
    # the second and later switches, retaining negatives for stalled trajectories.
    hits = event.sum(-1)
    weight = valid.float() * (
        1 + 2 * (F.pad(hits, (0, 2)) + F.pad(hits, (1, 1)) + F.pad(hits, (2, 0)))
    )
    error = F.smooth_l1_loss(
        (pred[..., :2].sigmoid() - batch["future_share"]) / 0.25,
        torch.zeros_like(pred[..., :2]),
        reduction="none",
    ).mean(-1)
    return 0.025 * ((weight * error).sum() / weight.sum().clamp_min(1) + onset)
