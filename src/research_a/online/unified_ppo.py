"""Physical PPO with one gated, differentiable auxiliary rollout per window."""

import torch
from torch import nn

from research_a.online.course_ppo import PhysicalPPO
from research_a.online.policy import frozen


def eligible_starts(replay, curriculum, size, generator):
    """One validated family per rollout. Never reuse approval for unseen levels."""
    ticks = torch.arange(replay.oldest, replay.count, device=replay.device)[:, None]
    env = torch.arange(replay.num_envs, device=replay.device)
    slots = ticks.flatten() % replay.capacity
    family = replay.data["family"][slots]
    level = replay.data["level"][slots]
    allowed = curriculum.horizons[family]
    current = torch.cat((curriculum.current.new_zeros(1), curriculum.current))
    keep = (allowed > 0) & (level == current[family]) & replay._eligible(ticks, env, 1)
    t, w = keep.nonzero(as_tuple=True)
    if not len(t):
        return None
    groups = family[t, w]
    selected = groups[torch.randint(len(t), (), generator=generator, device=t.device)]
    pool = (groups == selected).nonzero().flatten()
    ids = pool[torch.randint(len(pool), (size,), generator=generator, device=t.device)]
    batch = replay.read(ticks[t[ids], 0], w[ids], starts_only=True)
    batch["imagination_command"] = batch["command"][:, 0]
    return batch, int(curriculum.horizons[selected]), int(selected)


def combine(actor, loss, coefficient, stats):
    """Bound auxiliary gradient before the common clip and Adam step."""
    params = tuple(actor.parameters())
    auxiliary = torch.autograd.grad(loss, params)
    norm = torch.stack([x.square().sum() for x in auxiliary]).sum().sqrt()
    base = torch.stack([p.grad.square().sum() for p in params]).sum().sqrt()
    dot = sum((p.grad * g).sum() for p, g in zip(params, auxiliary, strict=True))
    cosine = dot / (base * norm).clamp_min(1e-12)
    weight = (0.25 * base / norm.clamp_min(1e-12)).clamp_max(coefficient)
    if not torch.isfinite(norm) or not torch.isfinite(loss):
        stats["imag_rejected"] = True
        return
    for p, grad in zip(params, auxiliary, strict=True):
        p.grad.add_(grad * weight)
    stats.update(
        imag_grad=float(norm),
        grad_cosine=float(cosine),
        imag_weight=float(weight),
        imag_loss=float(loss.detach()),
    )


def diagnostics(replay, steps, rewards, advantage):
    slots = (
        torch.arange(replay.count - steps, replay.count, device=replay.device)
        % replay.capacity
    )
    d = replay.data
    fz = d["foot_force"][slots, :, :, 2]
    stats = {
        "single_support": float(
            ((fz >= 35) & (fz.flip(-1) <= 10)).any(-1).float().mean()
        )
    }
    for name in ("first_landing", "second_landing"):
        for flag, tag in ((True, "ar"), (False, "ordinary")):
            hit = (d[name][slots] & (d["perturbed"][slots] == flag)).flatten()
            if hit.any():
                stats[tag + "_" + name] = {
                    "count": int(hit.sum()),
                    "reward": float(rewards[hit].mean()),
                    "advantage": float(advantage[hit].mean()),
                    "positive_fraction": float((advantage[hit] > 0).float().mean()),
                }
    return stats


class UnifiedPPO(PhysicalPPO):
    def __init__(self, policy, args):
        super().__init__(policy, args.actor_lr, epochs=1)
        self.args = args

    def update_window(self, collector, generator):
        p, r = self.policy, collector.replay
        x, old, action, features, target, adv = self.targets(r)
        advantage = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        stats = diagnostics(r, len(self.inputs), self.physical_rewards, advantage)
        stats.update(horizon=0, imag_weight=0.0, adam_steps=0)
        c = collector.env.curriculum
        imagined = None
        if self.args.imag_weight and c.horizons.any():
            imagined = eligible_starts(r, c, self.args.actor_batch, generator)
        variance = p.actor.action_noise**2
        rows = []
        for j, ids in enumerate(torch.randperm(len(x), device=x.device).chunk(4)):
            self.optimizer.zero_grad(set_to_none=True)
            p.critic_opt.zero_grad(set_to_none=True)
            mean = p.actor.predict(x[ids])
            change = (action[ids] - old[ids]).square() - (action[ids] - mean).square()
            ratio = (change.sum(1) / (2 * variance)).clamp(-20, 20).exp()
            clipped = ratio.clamp(0.8, 1.2)
            loss = -torch.minimum(
                ratio * advantage[ids], clipped * advantage[ids]
            ).mean()
            symmetry = (
                (p.actor.predict(self.mirrored[ids]) - p.mirror.action(mean))
                .square()
                .mean()
            )
            value_loss = (
                (p.critic(features[ids]).flatten() - target[ids]).square().mean()
            )
            (loss + self.args.symmetry_weight * symmetry + value_loss).backward()
            if j == 0 and imagined is not None:
                batch, horizon, family = imagined
                branch = collector.depth.branch(r, batch)
                with frozen(p.wm), frozen(p.critic):
                    auxiliary = p.loss(batch, horizon, branch)[0]
                    combine(p.actor, auxiliary, self.args.imag_weight, stats)
                stats.update(horizon=horizon, imagined_family=family)
            if j == 0:
                stats.update(
                    gate_grad=float(p.actor.gate.weight.grad.norm()),
                    terrain_grad=float(p.actor.terrain_encoder[0].weight.grad.norm()),
                )
            grad = nn.utils.clip_grad_norm_(
                p.actor.parameters(), 1.0, error_if_nonfinite=True
            )
            nn.utils.clip_grad_norm_(
                p.critic.parameters(), 1.0, error_if_nonfinite=True
            )
            self.optimizer.step()
            p.critic_opt.step()
            stats["adam_steps"] += 1
            with torch.no_grad():
                kl = (p.actor.predict(x) - old).square().sum(-1).mean() / (2 * variance)
                rows.append(
                    torch.stack(
                        (
                            loss,
                            value_loss,
                            symmetry,
                            grad,
                            (clipped != ratio).float().mean(),
                            kl,
                        )
                    )
                )
                if kl > self.args.max_kl:
                    break
        with torch.no_grad():
            for dest, src in zip(p.ema.parameters(), p.actor.parameters(), strict=True):
                dest.lerp_(src, 0.005)
            for dest, src in zip(p.ema.buffers(), p.actor.buffers(), strict=True):
                dest.copy_(src)
            prop, terrain, gate = p.actor.fusion(x)
            stats.update(
                gate_mean=float(gate.mean()),
                terrain_ratio=float(
                    (terrain * gate).norm() / prop.norm().clamp_min(1e-8)
                ),
                kl_final=float(kl),
                kl_stopped=len(rows) < 4,
                action_delta=float((p.actor.predict(x) - old).abs().mean()),
                advantage_std=float(adv.std(unbiased=False)),
                critic_target_mean=float(target.mean()),
            )
            stats.update(
                zip(
                    (
                        "actor_loss",
                        "critic_loss",
                        "mirror_loss",
                        "actor_grad",
                        "clip_fraction",
                        "kl_mean",
                    ),
                    torch.stack(rows).mean(0).tolist(),
                    strict=True,
                )
            )
        return stats
