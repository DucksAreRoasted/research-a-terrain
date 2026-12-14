"""Differentiable flat-ground actor and independent critic updates."""

import copy
import gc
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from research_a.models.rollout import heading, mv, unpack
from research_a.online.dynamics import dynamics_step, optimizers
from research_a.online.normalization import NormalizedCritic
from research_a.online.optimization import tgi_optimizers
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

    @staticmethod
    def terrain(scan):
        feet = scan.reshape(len(scan), 2, 51).flip(1)
        centers = torch.stack((feet[..., 0], -feet[..., 1]), -1)
        heights = feet[..., 2:].reshape(-1, 2, 7, 7).flip(-1).flatten(2)
        return torch.cat((centers, heights), -1).flatten(1)

    def observations(self, h):
        angles = self.action(h[..., 9:].unflatten(-1, (3, 29))).flatten(-2)
        return torch.cat((h[..., :9] * self.body, angles), -1)


def frame(state, default, target):
    _, r, q, v, w, dq = state
    return torch.cat((-r[:, 2, :], mv(r.mT, v), w, q - default, dq, target), 1)


def flat_returns(
    rewards, survival, values, events=None, *, event_delay=0, recovery_weight=0.0
):
    """Delay only the actor bootstrap. Optional recovery spans the full horizon.

    A negative continuation can give the actor a direct incentive to terminate.
    Guard only that derivative, preserving the derivative through future values.
    The additional cost is the discounted probability of first failure. It is
    actor-only and does not stop at the touchdown bootstrap.
    """
    if not 0 <= recovery_weight < math.inf:
        raise ValueError("Expected a finite nonnegative recovery weight")
    if event_delay < 0:
        raise ValueError("Negative event delay")
    g = values[-1]
    returns = []
    if recovery_weight:
        failure = torch.zeros_like(g)
    for t in reversed(range(len(rewards))):
        if events is not None and t >= event_delay:
            g = torch.where(events[t - event_delay], values[t + 1], g)
        if recovery_weight:
            s = survival[t]
            # Zero forward correction. d(s*g)/ds becomes max(g, 0).
            correction = (s - s.detach()) * (-g.detach()).clamp_min(0)
            g = rewards[t] + 0.99 * (s * g + correction)
            failure = (1 - s) + 0.99 * s * failure
        else:
            g = rewards[t] + 0.99 * survival[t] * g
        returns.append(g)
    lam = values[-1].detach()
    targets = []
    for r, alive, v in zip(
        reversed(rewards), reversed(survival), reversed(values[1:]), strict=True
    ):
        lam = r.detach() + 0.99 * alive.detach() * (0.05 * v.detach() + 0.95 * lam)
        targets.append(lam)
    total = returns[-1]
    if recovery_weight:
        total = total - recovery_weight * failure
    return total, torch.stack(targets[::-1])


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


def imagination_step(
    actor, model, geo, joints, state, prev, history, mask, command, noise, *, impact
):
    mean = actor.mean(history, mask, command)
    z = mean + actor.imag_noise * noise
    target = joints.targets(actor.transform(z))
    # The score-function estimator fixes the sampled action and conditioning state.
    center = actor.mean(history.detach(), mask, command)
    fixed = z.detach()
    jac = (
        0.0
        if actor.linear_actions
        else 2 * (math.log(2) - fixed - F.softplus(-2 * fixed))
    )
    logp = (
        -0.5 * ((fixed - center) / actor.imag_noise).square()
        - math.log(actor.imag_noise * math.sqrt(2 * math.pi))
        - jac
    ).sum(1)
    state, out, forces = dynamics_step(
        model, geo, state, target, prev, with_force=impact
    )
    p, r = state[:2]
    live = torch.sigmoid((p[:, 2] - 0.5) * 60) * torch.sigmoid((r[:, 2, 2] - 0.65) * 40)
    following = torch.cat(
        (history[:, 1:], frame(state, joints.default, target)[:, None]), 1
    )
    following_mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
    return (
        state,
        target,
        out[:, 70:72].sigmoid(),
        forces,
        live,
        following,
        following_mask,
        logp,
        center,
    )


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
    flat_reward=None,
    imagined_critic=False,
    sample_mirror=False,
    step=imagination_step,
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
    imagined = []
    rewards, alive, inputs, logps, mirrors = [], [], [], [], []
    impact = flat_reward is not None and flat_reward.impact
    if sample_mirror:
        n = max(1, min(len(history), 4096 // horizon))
        mirror_indices = torch.randint(
            len(history), (horizon, n), device=history.device
        )
        mirror_histories, mirror_masks, mirror_commands = [], [], []
    with frozen(model), frozen(critic):
        for t in range(horizon):
            inputs.append(torch.cat((history.flatten(1), mask.float(), command), 1))
            noise_count = len(stop) if paired_weight else len(history)
            noise = torch.randn(
                noise_count, 29, device=history.device, dtype=history.dtype
            )
            if paired_weight:
                noise = noise.repeat(2, 1)
            if sample_mirror:
                ids = mirror_indices[t]
                mirror_histories.append(history.detach()[ids])
                mirror_masks.append(mask[ids])
                mirror_commands.append(command[ids])
            (
                state,
                target,
                contacts,
                forces,
                live,
                next_history,
                next_mask,
                logp,
                center,
            ) = step(
                actor,
                model,
                geo,
                joints,
                state,
                prev,
                history,
                mask,
                command,
                noise,
                impact=impact,
            )
            logps.append(logp)
            if not sample_mirror:
                reflected = actor.mean(
                    mirror.observations(history.detach()),
                    mask,
                    command * mirror.command,
                )
                mirrors.append(
                    (
                        actor.transform(reflected)
                        - mirror.action(actor.transform(center))
                    )
                    .square()
                    .mean(1)
                )
            if paired_weight:
                speeds.append(mv(heading(state[1]).mT, state[3])[:, 0])
            alive.append(live)
            if flat_reward is None:
                smooth = ((target - prev) / 0.25).square().mean(1)
                rewards.append(reward(state, command) - 0.1 * smooth - 2 * (1 - live))
            else:
                imagined.append(
                    (
                        *state,
                        contacts,
                        target,
                        prev,
                        *((forces,) if impact else ()),
                    )
                )
            history, mask, prev = next_history, next_mask, target
        inputs.append(torch.cat((history.flatten(1), mask.float(), command), 1))
        if flat_reward is not None:
            # Batch FK and reward over the whole horizon, preserving gradients.
            fields = [torch.cat(xs) for xs in zip(*imagined, strict=True)]
            rewards = flat_reward(
                fields[:6], command.repeat(horizon, 1), *fields[6:]
            ).chunk(horizon)
        x = torch.stack(inputs)
        values = critic(x).squeeze(-1)
        # The aligned objective differentiates the terminal state value directly.
        # The legacy objective isolates that derivative for the norm guard.
        g, targets = flat_returns(
            rewards, alive, values if imagined_critic else values.detach()
        )
        advantage = targets - values[:-1].detach()
        adv = (advantage - advantage.mean()) / advantage.std(correction=0).clamp_min(
            1e-5
        )
        weights = torch.cat(
            (torch.ones_like(adv[:1]), torch.stack(alive[:-1]).detach())
        ).cumprod(0)
        lr_loss = -(weights * adv * torch.stack(logps)).mean()
        if sample_mirror:
            hs, ms, cs = map(
                torch.cat, (mirror_histories, mirror_masks, mirror_commands)
            )
            picked = torch.randint(len(hs), (min(4096, len(hs)),), device=hs.device)
            hs, ms, cs = hs[picked], ms[picked], cs[picked]
            original = actor.transform(actor.mean(hs, ms, cs))
            reflected = actor.transform(
                actor.mean(
                    mirror.observations(hs),
                    ms,
                    cs * mirror.command,
                )
            )
            error = (reflected - mirror.action(original)).square().mean(1)
            symmetry = (
                weights.gather(1, mirror_indices).flatten()[picked] * error
            ).mean()
        else:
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
            loss if imagined_critic else loss + bootstrap * terminal,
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


class ActorGraph:
    """Capture one fixed-size imagination and backward with live model weights."""

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        self.graph = None
        self.warmups = 0
        self.step = torch.compile(imagination_step, fullgraph=True, dynamic=False)

    def run(self, policy, model, geo, batch, command, bootstrap):
        if self.warmups == 0:
            self.batch = {
                key: torch.empty_like(batch[key])
                for key in ("state", "previous", "history", "history_mask")
            }
            self.command = torch.empty_like(command)
        for key, value in self.batch.items():
            value.copy_(batch[key])
        self.command.copy_(command)
        if self.graph is not None:
            self.graph.replay()
            return self.outputs

        current = torch.cuda.current_stream(command.device)
        self.stream.wait_stream(current)
        restore_gc = gc.isenabled()
        if restore_gc:
            gc.disable()
        try:
            with torch.cuda.stream(self.stream):
                if self.warmups < 2:
                    outputs = policy.rollout(
                        model, geo, self.batch, self.command, bootstrap
                    )
                    outputs[0].backward()
                else:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self.stream):
                        outputs = policy.rollout(
                            model, geo, self.batch, self.command, bootstrap
                        )
                        outputs[0].backward()
                    graph.replay()
                    self.outputs = outputs
                    self.graph = graph
        finally:
            current.wait_stream(self.stream)
            if restore_gc:
                gc.enable()
        self.warmups += 1
        return outputs


class Policy:
    def __init__(
        self,
        actor,
        joints,
        *,
        imagined_critic=False,
        actor_graph=False,
        sample_mirror=False,
    ):
        self.imagined_critic = imagined_critic
        if actor_graph and not imagined_critic:
            raise ValueError("Actor CUDA Graph requires the imagined Critic objective")
        self.actor_graph = ActorGraph(joints.default.device) if actor_graph else None
        self.sample_mirror = sample_mirror
        self.actor = actor.requires_grad_(True)
        self.ema = copy.deepcopy(actor).requires_grad_(False)
        self.critic = nn.Sequential(
            nn.Linear((FRAME + 1) * HISTORY + 3, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        ).to(joints.default.device)
        if actor.norm is not None:
            self.critic = NormalizedCritic(self.critic).to(joints.default.device)
        if actor.tgi_optim:
            self.actor_opts = tgi_optimizers(actor, "actor")
            self.critic_opts = tgi_optimizers(self.critic, "critic")
        else:
            self.actor_opts = optimizers(actor)
            self.critic_opts = optimizers(self.critic)
        self.mirror = Mirror(joints)
        self.joints = joints
        self.joints.linear_actions = actor.linear_actions
        self.critic_epochs = 1
        self.updates = 0
        self.calibration_steps = 0
        self.horizon = HORIZON
        self.bootstrap = 1.0 if imagined_critic else 0.0
        self.balance_weight = 0.0
        self.paired_weight = 0.0
        self.absolute_pair = False
        self.flat_reward = None

    def rollout(self, model, geo, b, command, bootstrap):
        return imagine(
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
            flat_reward=self.flat_reward,
            balance_weight=self.balance_weight,
            paired_weight=self.paired_weight,
            absolute_pair=self.absolute_pair,
            imagined_critic=self.imagined_critic,
            sample_mirror=self.sample_mirror,
            step=self.actor_graph.step if self.actor_graph else imagination_step,
        )

    def update(self, model, geo, b, command, replay):
        # The capture records backward writing to newly allocated static
        # gradient buffers. Replays reuse those same buffers.
        graph = self.actor_graph
        if graph is None or graph.graph is None:
            for opt in self.actor_opts:
                opt.zero_grad(set_to_none=True)
        bootstrap = min(self.bootstrap, self.updates / 100)
        if graph is None:
            loss, x, y, g, symmetry, terminal = self.rollout(
                model, geo, b, command, bootstrap
            )
        else:
            loss, x, y, g, symmetry, terminal = graph.run(
                self, model, geo, b, command, bootstrap
            )
        if not torch.isfinite(loss) or not torch.isfinite(y).all():
            raise FloatingPointError("Invalid imagined return")
        if graph is not None:
            scale = 1.0
        elif self.imagined_critic:
            loss.backward()
            scale = 1.0
        else:
            scale = guarded_backward(loss, terminal, self.actor.parameters(), bootstrap)
        norm = nn.utils.clip_grad_norm_(
            self.actor.parameters(), 1.0, error_if_nonfinite=True
        )
        data = x.flatten(0, 1)
        labels = y.flatten()
        if isinstance(self.critic, NormalizedCritic):
            self.critic.observe(data)
        # Anchor the value scale with observed outcomes when available.
        # One eighth of worlds are reserved for monitoring this calibration.
        use_real = False
        if not self.imagined_critic:
            real_x, real_y = physical_targets(replay, b, calibration=True)
            use_real = len(real_y) >= 64
        losses = []
        for _ in range(self.critic_epochs):
            for i, ids in enumerate(
                torch.randperm(len(labels), device=x.device).chunk(4)
            ):
                for opt in self.critic_opts:
                    opt.zero_grad(set_to_none=True)
                predicted = self.critic(data[ids]).flatten()
                if self.imagined_critic:
                    value_loss = F.mse_loss(predicted, labels[ids])
                else:
                    value_loss = F.smooth_l1_loss(predicted, labels[ids])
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
        self.sync_stats()
        self.updates += 1
        return {
            "actor_graph_captured": graph is not None and graph.graph is not None,
            "actor_loss": loss.item(),
            "imagined_steps": len(y),
            "imagined_starts": y.shape[1],
            "balance_weight": self.balance_weight,
            "paired_weight": self.paired_weight,
            "absolute_pair": self.absolute_pair,
            "terminal_grad_scale": scale,
            "physical_weight": 0.9 if use_real else 0.0,
            "physical_labels": len(real_y) if use_real else 0,
            "critic_steps": len(losses),
            "critic_loss": torch.stack(losses).mean().item(),
            "actor_grad": norm.item(),
            "imagined_return": g.item(),
            "mirror_loss": symmetry.item(),
        }

    @torch.no_grad()
    def sync_stats(self):
        for target, source in zip(
            self.ema.buffers(), self.actor.buffers(), strict=True
        ):
            target.copy_(source)

    def state_dict(self):
        return {
            "bootstrap": self.bootstrap,
            "critic_epochs": self.critic_epochs,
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
        self.critic_epochs = s.get("critic_epochs", 1)
        self.bootstrap = 1.0 if self.imagined_critic else s.get("bootstrap", 0.0)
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
    if "flat_reward" in data:
        physical = data["flat_reward"][slot, env]
    else:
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
