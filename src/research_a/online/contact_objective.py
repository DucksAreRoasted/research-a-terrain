"""M7.1 optional auxiliary supervision on physical touchdown pairs."""

import torch
from torch.nn import functional as F

from research_a.robots.g1 import CONTROL_DT


def joint_terms(force, moment, error, impulse, strike, *, variant="joint", risk=None):
    """World-frame linear/angular impulses about each foot's own step-start site.

    A strike labels the first of two complete control intervals. The final
    interval alone has no successor in the window and cannot start a pair.
    """
    predicted = torch.cat((force, moment), -1) * CONTROL_DT
    diff = predicted - impulse
    pair = diff[:, :-1] + diff[:, 1:]
    hits = strike[:, :-1].to(error.dtype)
    if variant not in {"relative", "wrench", "joint", "risk"}:
        raise ValueError(f"Unsupported supervision {variant}")
    if variant == "risk":
        if risk is None:
            raise ValueError("Risk weights require measured labels")
        hits = hits * (1 + 2 * risk[:, :-1].to(error.dtype))
    active = hits.amax(-1)

    def robust(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none").mean(-1)

    def mean(x, mask):
        return (x * mask).sum() / mask.sum().clamp_min(1)

    # Supervise each moment as well as the integrated wrench so an early
    # and late error cannot cancel. Use every foot, including non-striking stance.
    point = robust(diff[..., 3:] / 0.1)
    if variant == "risk":
        moment_term = mean(point, 1 + 2 * (strike & risk).to(error.dtype))
    else:
        moment_term = point.mean()
    moment_term = moment_term + mean(robust(pair[..., 3:] / 0.2), hits)
    impulse_term = mean(robust(pair[..., :3] / 2.0), hits)
    dq = error[..., 41:53]
    response = (
        robust(error[..., 6:9] / 0.04)
        + robust(error[..., 9:12] / 0.2)
        + robust(dq / 0.6)
    ) / 3
    legs = relative_errors(error)

    def both(x):
        return mean((x[:, :-1] + x[:, 1:]) * 0.5, active)

    terms = {
        "impulse_loss": 0.10 * impulse_term,
        "moment_loss": 0.08 * moment_term,
        "response_loss": 0.10 * both(response),
        "relative_loss": 0.10 * both(legs),
    }
    if variant == "relative":
        return {"relative_loss": terms["relative_loss"]}
    if variant == "wrench":
        return {k: terms[k] for k in ("impulse_loss", "moment_loss")}
    return terms


@torch.no_grad()
def replay_prefix(replay, batch):
    """Three preceding loads from the eligible history, never across resets."""
    lag = torch.arange(3, 0, -1, device=batch["start"].device)
    slots = (batch["start"][:, None] - lag) % replay.capacity
    loads = replay.data["foot_force"][slots, batch["env"][:, None], :, 2]
    # Only the z axis carries normal load. A missing history is not flight.
    return loads.masked_fill((batch["step"][:, :1] < lag)[..., None], 10.0)


def support_events(prefix, load):
    """New contact after 3 unloaded ticks and sustained change of dominant foot."""
    z = torch.cat((prefix, load), 1)
    strike = (z[:, 3:] >= 35) & (z[:, :-3] < 10) & (z[:, 1:-2] < 10) & (z[:, 2:-1] < 10)
    previous = z[:, 2:-3]
    first, middle, last = load[:, :-2], load[:, 1:-1], load[:, 2:]
    change = (
        (previous.flip(-1) >= 100)
        & (previous.flip(-1) > previous)
        & (first >= 100)
        & (middle >= 100)
        & (middle > middle.flip(-1))
        & (last >= 100)
        & (last > last.flip(-1))
        & (first > first.flip(-1))
    )
    return strike, change


def relative_errors(error):
    dq = error[..., 41:53]
    diff = dq[..., :6] - dq[..., 6:]

    def robust(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none").mean(-1)

    return robust(diff / 0.6) + robust(diff[..., :1] / 0.3)


def motion_terms(predicted, measured, error, prefix, *, transfer=False):
    """B plus optional three-tick support sharing. Masks depend only on physics."""
    strike, change = support_events(prefix, measured[..., 2])
    hits = strike[:, :-1].any(-1).to(error.dtype)
    legs = relative_errors(error)
    pair = (legs[:, :-1] + legs[:, 1:]) * 0.5
    terms = {"relative_loss": 0.10 * (hits * pair).sum() / hits.sum().clamp_min(1)}
    if transfer:

        def share(force):
            z = force[..., 2].clamp_min(0)
            return z / z.sum(-1, keepdim=True).clamp_min(100.0)

        delta = (share(predicted) - share(measured)) / 0.20
        curve = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")
        avg = (curve[:, :-2] + curve[:, 1:-1] + curve[:, 2:]) / 3
        terms["transfer_loss"] = 0.05 * (avg * change).sum() / change.sum().clamp_min(1)
    return terms
