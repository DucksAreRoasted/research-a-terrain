"""Causal preview and replay-only supervision for three future support events."""

import torch
from torch.nn import functional as F

CELLS = 30
EVENTS = 3
HORIZON = 80


def preview_grid(device):
    # Torso yaw frame, metres. Lateral index varies fastest.
    return torch.cartesian_prod(torch.linspace(.35, 1.35, 6, device=device),
                                torch.linspace(-.32, .32, 5, device=device))


def mirror_preview(scan):
    return scan.reshape(-1, 2, 6, 5).flip(-1).flatten(1)


@torch.no_grad()
def support_examples(replay, batch):
    """Time, side, forward displacement and occurrence. Censor incomplete horizons."""
    start, env = batch["start"], batch["env"]
    data = replay.data
    first = start % replay.capacity
    # Two unloaded samples, followed by three loaded samples. Do not count
    # stance at the start of a clip as a landing, even across ring wrap.
    ticks = start[:, None] + torch.arange(-2, HORIZON, device=start.device)
    slots = ticks.clamp(replay.oldest, replay.count - 1) % replay.capacity
    rows = env[:, None]
    same = data["episode"][slots, rows] == data["episode"][first, env, None]
    valid = same & (ticks >= replay.oldest) & (ticks < replay.count)
    if "impulse_velocity" in data:
        valid &= ~(data["impulse_velocity"][slots, rows].abs().amax(-1) > 0)
    observed = valid[:, 2:].int().cumprod(1).bool()
    # Invalid history only excludes events that need those two samples.
    load = data["foot_force"][slots, rows, :, 2]
    off = (load < 15) & valid[..., None]
    on = load > 35
    edge = off[:, :-4] & off[:, 1:-3] & on[:, 2:-2] & on[:, 3:-1] & on[:, 4:]
    edge = edge & observed[:, 2:, None]
    offsets = torch.arange(HORIZON - 2, device=start.device)
    idx = torch.where(edge.any(-1), offsets, HORIZON).topk(EVENTS, largest=False).values
    hit = idx < HORIZON
    safe = idx.clamp_max(HORIZON - 3)
    sides = edge.gather(1, safe[..., None].expand(-1, -1, 2))
    ended = (observed & data["fallen"][slots[:, 2:], rows]).any(1)
    known = hit | (ended | observed[:, -1])[:, None]
    base = data["state"][first, env]
    pos = data["next_state"][slots[:, 2:].gather(1, safe), rows, :2]
    w, x, y, z = base[:, 3:7].unbind(1)
    forward = F.normalize(torch.stack((1 - 2*(y*y + z*z), 2*(x*y + w*z)), 1), dim=1)
    progress = ((pos - base[:, None, :2]) * forward[:, None]).sum(-1)
    target = torch.stack((hit.float(), (safe+1)/HORIZON, sides[..., 0].float(), progress), -1)
    mask = torch.stack((known, hit, hit & (sides.sum(-1) == 1), hit), -1)
    return dict(m9_scan=data["m9_scan"][first, env],
                m9_target=target, m9_mask=mask)


def forecast_loss(actor, batch):
    # These same 12 neurons directly feed the 29 action outputs at inference.
    # Use the physical command and scan, never the resampled imagination command.
    encoded = actor.encode(batch["history"], batch["history_mask"],
                           batch["command"][:, 0], batch["m9_scan"])
    hidden = actor.net[:-1](encoded)
    pred = hidden[:, :EVENTS*4].reshape(-1, EVENTS, 4)
    mask = batch["m9_mask"]
    error = F.smooth_l1_loss(pred, batch["m9_target"], reduction="none")
    return error.masked_fill(~mask, 0.).sum() / mask.sum().clamp_min(1)
