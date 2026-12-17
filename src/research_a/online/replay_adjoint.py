"""Local closed-loop derivatives along a nominal simulator rollout.

The measured transition defect is held fixed during linearization. This is
a training-only derivative estimate; it cannot predict a new finite trajectory.
"""

import math

import torch

from research_a.models.rollout import mv, unpack
from research_a.online.dynamics import dynamics_step
from research_a.online.policy import frame


def transport(prediction, measured):
    """Translate Euclidean residuals, transport rotations by a fixed right offset."""
    out = []
    for i, (pred, ref) in enumerate(zip(prediction, measured, strict=True)):
        if i == 1:
            # Rotate the tangent into the measured end frame.
            out.append(pred @ (pred.detach().mT @ ref))
        else:
            out.append(ref + (pred - pred.detach()))
    return tuple(out)


def active_steps(bad):
    """The first terminal step contributes once. Do not differentiate after it."""
    return torch.cat([torch.ones_like(bad[:1]), bad[:-1].int().cumsum(0) == 0])


def unit_direction(g):
    norm = g.double().norm(dim=-1, keepdim=True)
    return (g / norm.clamp_min(1e-14)).to(g.dtype)


def local_gradient(
    actor,
    wm,
    geo,
    joints,
    reward,
    record,
    first_previous,
    split,
    pulses,
    *,
    all_ticks=False,
    stage_utility=None,
):
    """Backpropagate through one transition at a time, keeping memory bounded.

    The cost is the sum of soft failure risks up to the first terminal step.
    Return a derivative per continuation before aggregating them at the root.
    """
    raw, targets = record["raw"], record["target"]
    active = active_steps(record["bad"].squeeze(-1))
    if split < 8 or not 0 < split < len(raw):
        raise ValueError("Need eight early ticks before the fork")
    adj = None
    early = torch.zeros_like(first_previous)
    action_error = []
    derivatives = []
    for i in reversed(range(len(raw))):
        state = tuple(v.detach().requires_grad_() for v in unpack(raw[i]))
        prev = (targets[i - 1] if i else first_previous).detach().requires_grad_()
        obs = frame(state, joints.default, prev)
        cmd, scan = record["cmd"][i], record["scan"][i]
        a = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        if split <= i < split + 8:
            a = a + pulses * math.sin(math.pi * (i - split + 1) / 9)
        u = joints.targets(a.clamp(-10, 10))
        action_error.append((u.detach() - targets[i]).abs().amax())
        u_ref = targets[i] + (u - u.detach())
        pred, _, _ = dynamics_step(wm, geo, state, u_ref, prev)
        nxt = transport(pred, unpack(record["nxt"][i]))
        cost = reward.termination(nxt, soft=True)
        surrogate = -cost if stage_utility is None else stage_utility(nxt, cmd, cost)
        if adj is not None:
            for v, j in zip((*nxt, u_ref), adj, strict=True):
                surrogate = surrogate + (v * j).flatten(1).sum(1)
        # No future observation, command or policy parameter is differentiated.
        grads = torch.autograd.grad((surrogate * active[i]).sum(), (*state, prev, a))
        adj = grads[:-1]
        if all_ticks:
            derivatives.append(grads[-1])
        if i < 8:
            early = early + grads[-1] * math.sin(math.pi * (i + 1) / 9)
    if all_ticks:
        early = torch.stack(derivatives[::-1])
    return early, torch.stack(action_error).max()


def slow_windows(z, horizon=30):
    """Pick up to three forward-command windows per episode, 40 ticks apart."""
    state = unpack(z["nxt"].flatten(0, 1))
    vel = mv(state[1].mT, state[3])[:, 0].view_as(z["active"])
    cmd = z["cmd"][..., 0]
    deficit = (cmd - vel).unfold(0, horizon, 5).mean(-1)
    valid = (cmd > 0.30) & z["active"] & (z["raw"][..., 0] - z["origins"][:, 0] < 6.3)
    mask = valid.unfold(0, horizon, 5).all(-1)
    score = deficit.masked_fill(~mask, -1e5)
    windows = []
    for _ in range(3):
        v, i = score.max(0)
        use = v > 0.06
        windows.append(torch.stack([5 * i[use], use.nonzero().flatten()], 1))
        score.masked_fill_(
            (torch.arange(len(score), device=i.device)[:, None] - i).abs() < 8, -1e5
        )
    return torch.cat(windows).T
