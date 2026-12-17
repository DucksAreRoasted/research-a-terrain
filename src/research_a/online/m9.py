"""Causal preview and replay-only supervision for three future support events."""

import torch
from torch.nn import functional as F

CELLS = 30
EVENTS = 3
HORIZON = 80


# Preserve historical checkpoint coordinates, including linspace rounding.
LAYOUTS = ("legacy", "reach32", "stride48", "stride_fixed")

def preview_grid(device, layout="legacy"):
    # Torso yaw frame, metres. Lateral index varies fastest.
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown M9 preview layout {layout}")
    x = (torch.linspace(.35, 1.35, 6, device=device) if layout == "legacy"
         else torch.tensor([.15, .25, .35, .55, .85, 1.35], device=device))
    grid = torch.cartesian_prod(x, torch.linspace(-.32, .32, 5, device=device))
    if layout == "reach32":
        # Near rows follow foot lanes. Preserve full width for distant cues.
        grid[:15, 1] *= .11 / .16
    if layout in ("stride48", "stride_fixed"):
        # Keep the near anchor and two distant context rows fixed.
        grid = torch.cartesian_prod(
            torch.tensor([.15,.32,.47,.68,.95,1.35],device=device),
            torch.tensor([-.34,-.11,0.,.11,.34],device=device))
        grid[0, 1], grid[4, 1] = -.24, .24
    return grid


def complementary_grid(grid, fpm):
    """Place intermediate rows beyond the front of either FPM patch in each lane."""
    # fpm is the clipped, axis-aligned [B, 2, 49, 2] raster in torso coordinates.
    y = grid[5:10, 1]
    low, high = fpm[:, :, 0], fpm[:, :, -1]
    inside = (y >= low[..., 1:2] - .055) & (y <= high[..., 1:2] + .055)
    edge = torch.where(inside, high[..., 0:1], 0.).amax(1)
    mid = (edge + .06).clamp(.32, .59)
    x = grid[:, 0].expand(len(fpm), -1)
    shifted = torch.cat((x[:, :5],mid,(mid+.12).clamp_min(.47),(mid+.24).clamp_min(.68),x[:,20:]),1)
    return torch.stack((shifted,grid[:,1].expand_as(x)),2)


def smooth_grid(grid, centers, forward_stride):
    """Continuous lane overlap, before quantization of the two FPM centers."""
    lateral = (grid[None, None, 5:10, 1] - centers[:, :, 1:2]).abs()
    # Full influence inside the 15 cm half-width, then fade over two cells.
    weight = ((.25 - lateral) / .10).clamp(0., 1.)
    front = centers[:, :, :1] + .15 * forward_stride + .06
    mid = .32 + ((front - .32).clamp(0., .27) * weight).amax(1)
    x = grid[:, 0].expand(len(centers), -1)
    shifted = torch.cat((x[:, :5], mid, (mid + .12).clamp_min(.47),
                         (mid + .24).clamp_min(.68), x[:, 20:]), 1)
    return torch.stack((shifted, grid[:, 1].expand_as(x)), 2)


def mirror_preview(scan):
    # Height, visibility, then (v2 only) three rows of longitudinal offsets.
    return scan.unflatten(1, (-1, 5)).flip(-1).flatten(1)


def support_prediction(actor, hidden):
    """Decode normalized time, metres and probabilities in the label order."""
    if not actor.m9_v2:
        return hidden[:, :EVENTS*4].reshape(-1, EVENTS, 4)
    raw = actor.support_head(hidden).reshape(-1, EVENTS, 4)
    # Split the available time into three positive intervals and unused tail.
    # Reserve one tick per event and two ticks to confirm the last load.
    parts = F.pad(raw[:, :, 1], (0, 1)).softmax(1)[:, :EVENTS]
    time = (1. + (HORIZON - 2 - EVENTS) * parts).cumsum(1) / HORIZON
    return torch.stack((raw[:, :, 0].sigmoid(), time,
                        raw[:, :, 2].sigmoid(), .2 * raw[:, :, 3]), -1)


@torch.no_grad()
def rollout_command(current, initial, explore):
    """Keep deliberate stops and sampled exploration goals, refresh route steering."""
    stand = (initial == 0).all(1, keepdim=True)
    xy = torch.where(explore.reshape(-1, 1), initial[:, :2], current[:, :2])
    return torch.where(stand, initial, torch.cat((xy, current[:, 2:]), 1))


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
    explore = data["explore"][first, env] if "explore" in data else torch.zeros_like(start, dtype=torch.bool)
    return dict(m9_scan=data["m9_scan"][first, env], m9_explore=explore,
                m9_target=target, m9_mask=mask)


def forecast_loss(actor, batch):
    # V2 reads the shared trunk without assigning semantics to action neurons.
    # Use the physical command and scan, never the resampled imagination command.
    encoded = actor.encode(batch["history"], batch["history_mask"],
                           batch["command"][:, 0], batch["m9_scan"])
    hidden = actor.net[:-1](encoded)
    pred = support_prediction(actor, hidden)
    mask = batch["m9_mask"]
    target = batch["m9_target"]
    if actor.m9_v2:
        # One unit of error for a quarter-window or a 20 cm displacement.
        # Use tensor arithmetic only inside CUDA graph capture.
        residual = pred - target
        scaled = torch.stack((residual[..., 0], residual[..., 1] * 4.,
                              residual[..., 2], residual[..., 3] * 5.), -1)
        error = F.smooth_l1_loss(scaled, torch.zeros_like(scaled), reduction="none")
    else:
        error = F.smooth_l1_loss(pred, target, reduction="none")
    return error.masked_fill(~mask, 0.).sum() / mask.sum().clamp_min(1)
