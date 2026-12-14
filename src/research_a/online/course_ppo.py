"""On-policy physical comparison for the history-preserving TGI course actor."""

import torch
from torch import nn

from research_a.models.rollout import unpack


def advantages(reward, value, following, terminal, discount=.99, lam=.95):
    # The course has a finite deadline. Crossing, failure and deadline all end it.
    live = (~terminal).float()
    delta = reward + discount * live * following - value
    result = torch.empty_like(delta)
    tail = torch.zeros_like(delta[-1])
    for i in reversed(range(len(delta))):
        tail = delta[i] + discount * lam * live[i] * tail
        result[i] = tail
    return result


class PhysicalPPO:
    def __init__(self, policy, lr, *, epochs=None):
        self.policy = policy
        self.epochs = policy.critic_epochs if epochs is None else epochs
        self.optimizer = torch.optim.Adam(policy.actor.parameters(), lr=lr)
        self.inputs = []

    def collect(self, collector, steps, version):
        # Capture exactly the standardized inputs and means used before each
        # running-statistics update. Rebuilding them later changes the ratio.
        self.inputs.clear()
        collector.policy_inputs = self.inputs
        try:
            return collector.collect(steps, policy_version=version, update_norm=True)
        finally:
            collector.policy_inputs = None

    @torch.no_grad()
    def targets(self, replay):
        p = self.policy
        n = len(self.inputs)
        if not 0 < n <= replay.capacity:
            raise ValueError("Rollout must fit in replay")
        ids = torch.arange(replay.count-n, replay.count, device=replay.device) % replay.capacity
        def get(key):
            return replay.data[key][ids].flatten(0, 1)
        state, following = unpack(get("state")), unpack(get("next_state"))
        cmd, contact = get("command"), get("next_contact")
        reward, _ = p.geo.reward.score(following, cmd, contact.float(), get("target"),
                                      get("previous"), get("foot_force"))
        features = p.geo.reward.critic_features(state, get("contact"), cmd)
        next_cmd = get("following_command") if "following_command" in replay.data else p.geo.command(following)
        final = p.geo.reward.critic_features(following, contact, next_cmd)
        p.critic[0].update(features)
        value = p.critic(features).reshape(n, -1)
        after = p.critic(final).reshape(n, -1)
        done = (get("fallen") | get("timeout")).reshape(n, -1)
        if p.actor.rising_edge:
            reward = reward + p.geo.reward.rising_edge_reward(state, following, contact)
        if p.actor.directed_reward:
            reward = reward + 2*(following[0][:, 0]-state[0][:, 0]).clamp(-.02,.02) - get("fallen").float()
        adv = advantages(reward.reshape(n, -1), value, after, done)
        inputs, means, offsets, *extra = (torch.cat(items) for items in zip(*self.inputs))
        if extra:
            self.mirrored, = extra
            self.physical_rewards = reward
        return inputs, means, get("action") - offsets, features, (adv + value).flatten(), adv.flatten()

    def update(self, replay):
        p = self.policy
        x, old, action, features, target, adv = self.targets(replay)
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        variance = p.actor.action_noise ** 2
        for _ in range(self.epochs):
            for ids in torch.randperm(len(x), device=x.device).chunk(4):
                mean = p.actor.predict(x[ids])
                # At fixed sampled AR history, changing the Actor only shifts its mean.
                change = (action[ids] - old[ids]).square() - (action[ids] - mean).square()
                ratio = (change.sum(1)/(2*variance)).clamp(-20, 20).exp()
                loss = -torch.minimum(ratio*adv[ids], ratio.clamp(.8, 1.2)*adv[ids]).mean()
                value_loss = (p.critic(features[ids]).flatten()-target[ids]).square().mean()
                self.optimizer.zero_grad(set_to_none=True)
                p.critic_opt.zero_grad(set_to_none=True)
                (loss + value_loss).backward()
                for module in (p.actor, p.critic):
                    nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
                self.optimizer.step()
                p.critic_opt.step()
        with torch.no_grad():
            for dest, src in zip(p.ema.parameters(), p.actor.parameters(), strict=True):
                dest.lerp_(src, .005)
            for dest, src in zip(p.ema.buffers(), p.actor.buffers(), strict=True):
                dest.copy_(src)
        return dict(actor_loss=loss.item(), critic_loss=value_loss.item())
