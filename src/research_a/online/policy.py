"""Differentiable flat-ground actor and independent critic updates."""

import copy
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from research_a.models.rollout import advance, heading, mv, unpack
from research_a.online.dynamics import optimizers
from research_a.online.replay import FRAME, HISTORY, HORIZON


def reward(state, command):
    _, r, _, v, w, _ = state
    planar = mv(heading(r).mT, v)[:, :2]
    track = torch.exp(-((planar - command[:, :2]) / 0.3).square().sum(-1))
    yaw = torch.exp(-((mv(r, w)[:, 2] - command[:, 2]) / 0.5).square())
    upright = torch.exp(-8 * (1 - r[:, 2, 2]))
    return track + 0.25 * yaw + 0.5 * upright


@contextmanager
def frozen(module):
    flags = [p.requires_grad for p in module.parameters()]
    module.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(module.parameters(), flags, strict=True):
            p.requires_grad_(flag)


class Mirror:
    def __init__(self, joints):
        names = joints.names
        opposite = [
            n.replace("left_", "right_")
            if n.startswith("left_")
            else n.replace("right_", "left_")
            for n in names
        ]
        self.indices = torch.tensor(
            [names.index(name) for name in opposite], device=joints.default.device
        )
        self.sign = joints.default.new_tensor(
            [-1 if "roll" in name or "yaw" in name else 1 for name in names]
        )
        self.body = joints.default.new_tensor([1, -1, 1, 1, -1, 1, -1, 1, -1])
        self.command = joints.default.new_tensor([1, -1, -1])

    def action(self, x):
        return x.index_select(-1, self.indices) * self.sign

    def observations(self, h):
        angles = self.action(h[..., 9:].unflatten(-1, (3, 29))).flatten(-2)
        return torch.cat((h[..., :9] * self.body, angles), -1)


def frame(state, default, target):
    _, r, q, v, w, dq = state
    return torch.cat((-r[:, 2, :], mv(r.mT, v), w, q - default, dq, target), 1)


def flat_returns(rewards, survival, values):
    g = values[-1]
    returns = []
    for r, alive in zip(reversed(rewards), reversed(survival), strict=True):
        g = r + 0.99 * alive * g
        returns.append(g)
    lam = values[-1].detach()
    targets = []
    for r, alive, v in zip(
        reversed(rewards), reversed(survival), reversed(values[1:]), strict=True
    ):
        lam = r.detach() + 0.99 * alive.detach() * (0.05 * v.detach() + 0.95 * lam)
        targets.append(lam)
    return returns[-1], torch.stack(targets[::-1])


def balance_cost(state, command, geo):
    """Flat-ground proxy for pelvis drift relative to the two foot sites."""
    p, r, _, v, _, _ = state
    feet = geo.feet(state)[0]
    local = heading(r).mT
    offset = mv(local, p - feet.mean(1))[:, :2]
    speed_error = mv(local, v)[:, :2] - command[:, :2]
    # Inverted-pendulum time scale at a nominal pelvis height of 0.72 m.
    drift = offset + math.sqrt(0.72 / 9.81) * speed_error
    return F.smooth_l1_loss(
        drift / 0.10, torch.zeros_like(drift), reduction="none"
    ).sum(1)


def paired_speed_cost(slow, fast, gap, *, absolute):
    """Compare mean speeds for a stop command and a positive forward command."""
    error = (fast - slow - gap) / gap
    penalty = error.square()
    if absolute:
        # Gap alone is invariant to a common backward velocity. Adding the
        # sum error preserves its coefficient and anchors both speeds.
        penalty = penalty + ((fast + slow - gap) / gap).square()
    return penalty


def imagine(
    actor,
    critic,
    model,
    geo,
    joints,
    mirror,
    b,
    command,
    bootstrap,
    *,
    horizon=HORIZON,
    balance_weight=0.0,
    paired_weight=0.0,
    absolute_pair=False,
):
    initial = b["state"][:, 0]
    prev = b["previous"][:, 0]
    history, mask = b["history"], b["history_mask"]
    if paired_weight:
        # Replay supplies the physical labels for the original commands only.
        # Both imagined branches start from exactly the same causal history.
        initial, prev, history, mask = (
            torch.cat((x, x)) for x in (initial, prev, history, mask)
        )
        stop = torch.zeros_like(command)
        go = stop.clone()
        go[:, 0] = 0.2
        command = torch.cat((stop, go))
    state = unpack(initial)
    speeds = []
    rewards, alive, inputs, logps, mirrors = [], [], [], [], []
    with frozen(model), frozen(critic):
        for _ in range(horizon):
            inputs.append(torch.cat((history.flatten(1), mask.float(), command), 1))
            mean = actor.mean(history, mask, command)
            if paired_weight:
                noise = torch.randn_like(mean[: len(stop)]).repeat(2, 1)
            else:
                noise = torch.randn_like(mean)
            z = mean + 0.08 * noise
            a = z.tanh()
            # Score-function term treats the sampled action and its conditioning state as fixed.
            center = actor.mean(history.detach(), mask, command)
            fixed = z.detach()
            jac = 2 * (math.log(2) - fixed - F.softplus(-2 * fixed))
            logps.append(
                (
                    -0.5 * ((fixed - center) / 0.08).square()
                    - math.log(0.08 * math.sqrt(2 * math.pi))
                    - jac
                ).sum(1)
            )
            reflected = actor.mean(
                mirror.observations(history.detach()), mask, command * mirror.command
            )
            mirrors.append(
                (reflected.tanh() - mirror.action(center.tanh())).square().mean(1)
            )
            target = joints.targets(a)
            out = model(geo.features(state, target, prev))
            state = advance(state, out[:, :70])
            p, r = state[:2]
            if paired_weight:
                speeds.append(mv(heading(r).mT, state[3])[:, 0])
            live = torch.sigmoid((p[:, 2] - 0.5) * 60) * torch.sigmoid(
                (r[:, 2, 2] - 0.65) * 40
            )
            alive.append(live)
            smooth = ((target - prev) / 0.25).square().mean(1)
            rewards.append(reward(state, command) - 0.1 * smooth - 2 * (1 - live))
            history = torch.cat(
                (history[:, 1:], frame(state, joints.default, target)[:, None]), 1
            )
            mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
            prev = target
        inputs.append(torch.cat((history.flatten(1), mask.float(), command), 1))
        x = torch.stack(inputs)
        values = critic(x).squeeze(-1)
        # Keep the continuation value in the survival derivative and lambda
        # labels. Compute its state derivative separately on this same rollout.
        g, targets = flat_returns(rewards, alive, values.detach())
        advantage = targets - values[:-1].detach()
        adv = (advantage - advantage.mean()) / advantage.std(correction=0).clamp_min(
            1e-5
        )
        weights = torch.cat(
            (torch.ones_like(adv[:1]), torch.stack(alive[:-1]).detach())
        ).cumprod(0)
        lr_loss = -(weights * adv * torch.stack(logps)).mean()
        symmetry = (weights * torch.stack(mirrors)).mean()
        loss = -g.mean() + 0.1 * lr_loss + 2 * symmetry
        terminal_weight = weights[-1] * alive[-1].detach() * (0.99**horizon)
        if paired_weight:
            slow, fast = torch.stack(speeds).mean(0).chunk(2)
            support = torch.minimum(*terminal_weight.chunk(2))
            gap = go[:, 0] - stop[:, 0]
            penalty = paired_speed_cost(slow, fast, gap, absolute=absolute_pair)
            loss = loss + paired_weight * (support * penalty).mean()
        if balance_weight:
            # Only the actor sees this auxiliary objective. Stop gradients
            # through survival so termination cannot reduce the penalty.
            loss = (
                loss
                + balance_weight
                * (terminal_weight * balance_cost(state, command, geo)).mean()
            )
        terminal = -(terminal_weight * (values[-1] - values[-1].detach())).mean()
        return (
            loss + bootstrap * terminal,
            x[:-1].detach(),
            targets,
            g.detach().mean(),
            symmetry.detach(),
            terminal,
        )


def guarded_backward(loss, terminal, parameters, bootstrap):
    """Limit the terminal contribution to half the other actor gradient's norm."""
    if not bootstrap:
        loss.backward()
        return 0.0
    params = tuple(parameters)
    tail = torch.autograd.grad(terminal, params, retain_graph=True)
    (loss - bootstrap * terminal).backward()
    base_norm = torch.stack([p.grad.norm() for p in params]).norm()
    tail_norm = torch.stack([g.norm() for g in tail]).norm()
    scale = (0.5 * base_norm / tail_norm.clamp_min(1e-12)).clamp(max=bootstrap)
    for p, g in zip(params, tail, strict=True):
        p.grad.add_(scale * g)
    return scale.item()


class Policy:
    def __init__(self, actor, joints):
        self.actor = actor.requires_grad_(True)
        self.ema = copy.deepcopy(actor).requires_grad_(False)
        self.critic = nn.Sequential(
            nn.Linear((FRAME + 1) * HISTORY + 3, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        ).to(joints.default.device)
        self.actor_opts = optimizers(actor)
        self.critic_opts = optimizers(self.critic)
        self.mirror = Mirror(joints)
        self.joints = joints
        self.updates = 0
        self.calibration_steps = 0
        self.horizon = HORIZON
        self.bootstrap = 0.0
        self.balance_weight = 0.0
        self.paired_weight = 0.0
        self.absolute_pair = False

    def update(self, model, geo, b, command, replay):
        for opt in self.actor_opts:
            opt.zero_grad(set_to_none=True)
        bootstrap = min(self.bootstrap, self.updates / 100)
        loss, x, y, g, symmetry, terminal = imagine(
            self.actor,
            self.critic,
            model,
            geo,
            self.joints,
            self.mirror,
            b,
            command,
            bootstrap,
            horizon=self.horizon,
            balance_weight=self.balance_weight,
            paired_weight=self.paired_weight,
            absolute_pair=self.absolute_pair,
        )
        if not torch.isfinite(loss) or not torch.isfinite(y).all():
            raise FloatingPointError("Invalid imagined return")
        scale = guarded_backward(loss, terminal, self.actor.parameters(), bootstrap)
        norm = nn.utils.clip_grad_norm_(
            self.actor.parameters(), 1.0, error_if_nonfinite=True
        )
        data = x.flatten(0, 1)
        labels = y.flatten()
        # Anchor the value scale with observed outcomes when available.
        # One eighth of worlds are reserved for monitoring this calibration.
        real_x, real_y = physical_targets(replay, b, calibration=True)
        use_real = len(real_y) >= 64
        losses = []
        for i, ids in enumerate(torch.randperm(len(labels), device=x.device).chunk(4)):
            for opt in self.critic_opts:
                opt.zero_grad(set_to_none=True)
            value_loss = F.smooth_l1_loss(self.critic(data[ids]).flatten(), labels[ids])
            if use_real:
                observed = self.critic(real_x[i::4]).flatten()
                value_loss = 0.1 * value_loss + 0.9 * F.smooth_l1_loss(
                    observed, real_y[i::4]
                )
            if not torch.isfinite(value_loss):
                raise FloatingPointError("Invalid critic loss")
            value_loss.backward()
            nn.utils.clip_grad_norm_(
                self.critic.parameters(), 1.0, error_if_nonfinite=True
            )
            for opt in self.critic_opts:
                opt.step()
            losses.append(value_loss.detach())
        for opt in self.actor_opts:
            opt.step()
        with torch.no_grad():
            for avg, p in zip(
                self.ema.parameters(), self.actor.parameters(), strict=True
            ):
                avg.lerp_(p, 0.005)
        self.updates += 1
        return {
            "actor_loss": loss.item(),
            "imagined_steps": len(y),
            "imagined_starts": y.shape[1],
            "balance_weight": self.balance_weight,
            "paired_weight": self.paired_weight,
            "absolute_pair": self.absolute_pair,
            "terminal_grad_scale": scale,
            "physical_weight": 0.9 if use_real else 0.0,
            "physical_labels": len(real_y) if use_real else 0,
            "critic_loss": torch.stack(losses).mean().item(),
            "actor_grad": norm.item(),
            "imagined_return": g.item(),
            "mirror_loss": symmetry.item(),
        }

    def state_dict(self):
        return {
            "bootstrap": self.bootstrap,
            "horizon": self.horizon,
            "balance_weight": self.balance_weight,
            "paired_weight": self.paired_weight,
            "absolute_pair": self.absolute_pair,
            "ema": self.ema.state_dict(),
            "critic": self.critic.state_dict(),
            "opts": [o.state_dict() for o in (*self.actor_opts, *self.critic_opts)],
            "updates": self.updates,
        }

    def load_state_dict(self, s):
        self.ema.load_state_dict(s["ema"])
        self.critic.load_state_dict(s["critic"])
        for o, st in zip((*self.actor_opts, *self.critic_opts), s["opts"], strict=True):
            o.load_state_dict(st)
        self.updates = s["updates"]
        self.bootstrap = s.get("bootstrap", 0.0)
        self.horizon = s.get("horizon", HORIZON)
        self.balance_weight = s.get("balance_weight", 0.0)
        self.paired_weight = s.get("paired_weight", 0.0)
        self.absolute_pair = s.get("absolute_pair", False)


@torch.no_grad()
def physical_targets(replay, b, *, calibration=False, monitor=False):
    """Discount through the first physical failure, excluding censored traces."""
    t = b["start"][:, None] + torch.arange(
        min(replay.count, replay.capacity), device=replay.device
    )
    slot = t % replay.capacity
    env = b["env"][:, None]
    data = replay.data
    valid = t < replay.count
    fall = data["fallen"][slot, env] & valid
    ended = fall | data["timeout"][slot, env]
    before = (ended.long().cumsum(1) - ended.long()) == 0
    complete = (before & fall).any(1)
    # Reserve pairs so the monitoring split includes both commands.
    held_out = b["env"] % 16 < 2
    if calibration:
        complete &= ~held_out
    if monitor:
        complete &= held_out
    cmd = data["command"][slot, env]
    inputs = torch.cat(
        (b["history"].flatten(1), b["history_mask"].float(), cmd[:, 0]), 1
    )
    s = unpack(data["next_state"][slot, env].flatten(0, 1))
    smooth = (
        ((data["target"][slot, env] - data["previous"][slot, env]) / 0.25)
        .square()
        .mean(-1)
    )
    physical = (
        reward(s, cmd.flatten(0, 1)).reshape_as(smooth)
        - 0.1 * smooth
        - 2 * fall.float()
    )
    discount = 0.99 ** torch.arange(t.shape[1], device=t.device)
    actual = (physical * before * valid * discount).sum(1)[complete]
    return inputs[complete], actual


@torch.no_grad()
def check_value(critic, replay, seed, *, monitor=False):
    rng = torch.Generator(device=replay.device).manual_seed(seed)
    b = replay.sample(2048, generator=rng, starts_only=True)
    inputs, actual = physical_targets(replay, b, monitor=monitor)
    count = len(actual)
    if count < 64:
        return {"value_samples": count, "bootstrap": 0.0}
    v = critic(inputs).flatten()
    mae = (v - actual).abs().mean()
    center = v - v.mean()
    truth = actual - actual.mean()
    corr = (center @ truth) / (center.norm() * truth.norm()).clamp_min(1e-8)
    trusted = (corr >= 0.5) & (mae <= 0.5 * actual.abs().mean())
    return {
        "value_samples": count,
        "value_corr": corr.item(),
        "value_mae": mae.item(),
        "physical_return": actual.mean().item(),
        "predicted_value": v.mean().item(),
        "bootstrap": float(trusted.item()),
    }
