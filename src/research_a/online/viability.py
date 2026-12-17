"""M7.6: differentiate future closed-loop options through a shared prefix."""

import math
from dataclasses import dataclass

import torch

from research_a.models.rollout import mv, unpack
from research_a.online import btp_routes
from research_a.online.dynamics import dynamics_step
from research_a.online.gpu_course_depth import FixedImaginedDepth, GpuImaginedDepth
from research_a.online.policy import frame


@dataclass
class Root:
    raw: torch.Tensor
    previous: torch.Tensor
    route: torch.Tensor
    depth: GpuImaginedDepth | FixedImaginedDepth


def fork_depth(depth, k):
    """Preserve prefix frames; each child owns all its future exposure slots."""

    def expand(x):
        return x.repeat_interleave(k, 0) if x is not None else None

    n, w = depth.scratch.shape
    slots = torch.arange(
        n * k * w, dtype=torch.int32, device=depth.refs.device
    ).reshape(n * k, w)
    slots = slots + depth.sensor.live_slots + n * w
    if slots.numel() + n * w > math.prod(depth.sensor.branch_shape):
        raise ValueError("Insufficient camera scratch for branch count and horizon")
    # Keep every prefix slot read-only, even across staggered exposures.
    cls = type(depth)
    extra = () if cls is FixedImaginedDepth else (None,)
    branch = cls(
        depth.sensor,
        expand(depth.refs),
        expand(depth.stamps),
        expand(depth.start),
        expand(depth.steps),
        *extra,
        slots,
        rows=expand(depth.rows),
    )
    branch.offset = depth.offset
    return branch


def depth_start(s, refs, stamps, steps, horizon, now=200):
    width = (horizon + 4) // 5
    slots = torch.arange(
        len(steps) * width, device=refs.device, dtype=torch.int32
    ).reshape(len(steps), width)
    return GpuImaginedDepth(
        s,
        refs.clone(),
        stamps.clone(),
        torch.full_like(steps, now),
        steps.clone(),
        None,
        s.live_slots + slots,
    )


def options(load, velocity, cmd, risk, transfers=1):
    """Smooth support alternation, directional progress and survival.

    Input axes are time, batch and optional feature. A sustained dominant
    foot replaces the previous one; flight retains the previous foot.
    """
    z = ((load - 100) / 22).sigmoid()
    lead = z * ((load - load.flip(-1)).relu() / 64).tanh()
    stable = lead[:-2] * lead[1:-1] * lead[2:]
    last = stable[0]
    count = torch.zeros_like(last[:, 0])
    for p in stable[1:].unbind(0):
        count = count + (last.flip(-1) * p).sum(-1)
        last = p + last * (1 - p.sum(-1, keepdim=True))
    # No credit for standing still or moving opposite a commanded turn.
    unit = torch.cat((cmd.new_ones(2), cmd.new_full((1,), 0.4)))
    want = cmd * unit
    energy = want.square().sum((0, 2))
    ratio = (velocity * unit * want).sum((0, 2)) / energy.clamp_min(0.01)
    progress = ((ratio - 0.2) / 0.13).sigmoid()
    active = energy > 0.01 * len(cmd)
    balance = ((count - transfers + 0.5) / 0.25).sigmoid()
    survival = (1 - risk).clamp(min=1e-6).log().sum(0).exp()
    return survival * torch.where(active, balance * progress, torch.ones_like(progress))


def rollout(
    actor,
    suffix,
    wm,
    geo,
    joints,
    reward,
    root,
    pulses,
    split,
    horizon,
    *,
    trace=None,
    score_from=0,
    prefix_pulse=None,
    prefix_start=0,
):
    """Suffix policy weights may be frozen; keep its input derivatives live."""
    n, k, _ = pulses.shape
    if not 0 <= score_from <= horizon - 4:
        raise ValueError("Expected four or more scored ticks")
    if not 0 <= split <= horizon - 8 or len(root.raw) != n:
        raise ValueError("Need a valid prefix and at least eight suffix steps")
    if prefix_pulse is not None and (
        not 0 <= prefix_start <= split - 8 or prefix_pulse.shape != pulses[:, 0].shape
    ):
        raise ValueError("Need eight shared steps and one prefix pulse per root")
    state = unpack(root.raw)
    previous = root.previous
    route = root.route
    depth = root.depth
    if depth.offset != 0:
        raise ValueError("Reuse a fresh root for each rollout")

    def expand(x):
        return x.repeat_interleave(k, 0)

    loads, velocities, commands, risks = [], [], [], []
    for i in range(horizon):
        if i == split:
            state = tuple(expand(x) for x in state)
            previous = expand(previous)
            route = expand(route)
            depth = fork_depth(depth, k)
        policy = actor if i < split else suffix
        c = btp_routes.command(state, route, i).detach()
        scan = depth(state, c)
        obs = frame(state, joints.default, previous)
        a = policy.transform(policy.mean(obs[:, None], None, c, scan))
        if prefix_pulse is not None and prefix_start <= i < prefix_start + 8:
            a = a + prefix_pulse * math.sin(math.pi * (i - prefix_start + 1) / 9)
        if split <= i < split + 8:
            a = a + pulses.flatten(0, 1) * math.sin(math.pi * (i - split + 1) / 9)
        target = joints.targets(a.clamp(-10, 10))
        state, _, force = dynamics_step(
            wm, geo, state, target, previous, with_force=True
        )
        previous = target
        load = force[..., 2]
        risk = reward.termination(state, soft=True)
        if trace is not None:
            trace(i, state, c, load, target)
        if i >= score_from:
            velocity = torch.cat(
                [mv(state[1].mT, state[3])[:, :2], state[4][:, 2:3]], 1
            )
            loads.append(expand(load) if i < split else load)
            commands.append(expand(c) if i < split else c)
            velocities.append(expand(velocity) if i < split else velocity)
        risks.append(expand(risk) if i < split else risk)
    score = options(
        torch.stack(loads),
        torch.stack(velocities),
        torch.stack(commands),
        torch.stack(risks),
        max(1, (horizon - score_from) // 24),
    )
    return score.reshape(n, k)
