"""Random-start TGI. No policy, demonstration or PPO targets enter this path."""

import torch

from research_a.models.rollout import unpack
from research_a.online.dynamics import deltas
from research_a.online.replay import HORIZON


class SupportReplay:
    """Sample self-generated weight transfers before the flat gait gate.

    Classify the start using only the preceding load and current velocity.
    Eligibility for the dynamics target is checked separately. Policy starts
    never depend on survival or contact later in the rollout.
    """

    @torch.no_grad()
    def __init__(self, replay):
        self.replay = replay
        self.count = replay.count
        loads = replay.data["foot_force"][..., 2]
        single = ((loads >= 35) & (loads.flip(-1) <= 10)).any(-1)
        slot, world = (single & (replay.generation[:, None] >= replay.oldest)
                       & (replay.generation[:, None] + 1 < replay.count)).nonzero(as_tuple=True)
        tick = replay.generation[slot] + 1
        now = tick % replay.capacity
        valid = ((replay.data["step"][now, world] > 0)
                 & (replay.data["state"][now, world, 36] > .10))
        self.pools = {}
        for policy in (True, False):
            keep = valid & replay._eligible(tick, world, 1 if policy else HORIZON)
            self.pools[policy] = tick[keep], world[keep]

    @torch.no_grad()
    def sample(self, batch_size, *, generator, starts_only=False):
        r = self.replay
        if r.count != self.count:
            raise RuntimeError("Replay already published new transitions")
        ticks, worlds = self.pools[starts_only]
        n = min(batch_size // 4, len(ticks))
        pair = r.sample_indices(batch_size - n, generator=generator, starts_only=starts_only)
        if pair is None:
            return None
        if n:
            ids = torch.randperm(len(ticks), generator=generator, device=r.device)[:n]
            pair = torch.cat((pair[0], ticks[ids])), torch.cat((pair[1], worlds[ids]))
        return r.read(*pair, starts_only=starts_only)


class ColdStarts:
    """Keep one quarter of flat starts clean for the 0.45 m/s course check.

    Other flat starts vary speed and use a velocity impulse every 1-3 s.
    The 50 Hz clock is per environment, independent of the learner's updates.
    """

    def __init__(self, n, device):
        self.explore = torch.zeros(n, dtype=torch.bool, device=device)
        self.next_push = torch.zeros(n, dtype=torch.long, device=device)
        self.goal = torch.zeros(n, 2, device=device)
        self.initial = self.goal.new_tensor([0.5, 0.3, 0.2, 0.5, 0.5, 0.2] + [1.0] * 29)
        self.span = self.goal.new_tensor([0.5, 0.5, 0.4, 0.52, 0.52, 0.78])

    @torch.no_grad()
    def reset(self, rows, flat, velocity, generator):
        u = torch.rand(len(flat), 39, generator=generator, device=velocity.device)
        enabled = flat & (u[:, 0] < 0.75)
        self.explore[rows] = enabled
        self.next_push[rows] = 50 + (u[:, 1] * 101).long()
        # The directional course starts at x=.3 m, so keep travel forward.
        self.goal[rows, 0] = 0.25 + 0.75 * u[:, 2]
        self.goal[rows, 1] = 0.5 * u[:, 3] - 0.25
        velocity[rows] = torch.where(
            enabled[:, None], (2 * u[:, 4:] - 1) * self.initial, velocity[rows]
        )

    def command(self, base):
        cmd = base.clone()
        cmd[:, :2] = torch.where(self.explore[:, None], self.goal, base[:, :2])
        return cmd

    @torch.no_grad()
    def push(self, steps, velocity, generator):
        active = self.explore & (steps >= self.next_push)
        u = torch.rand(len(steps), 7, generator=generator, device=velocity.device)
        impulse = (2 * u[:, :6] - 1) * self.span * active[:, None]
        velocity[:, :6].add_(impulse)
        self.next_push.add_((50 + (u[:, 6] * 101).long()) * active)
        return impulse


@torch.no_grad()
def update_scales(model, geo, replay, ticks):
    """Update statistics once for each newly published physical transition."""
    if not 0 < ticks <= min(replay.count, replay.capacity):
        raise ValueError("Expected a published replay suffix")
    slots = torch.arange(replay.count - ticks, replay.count, device=replay.device)
    for part in (slots % replay.capacity).split(8):

        def get(key, part=part):
            return replay.data[key][part].flatten(0, 1)

        s = get("state")
        x = geo.features(unpack(s), get("target"), get("previous"))
        y = deltas(torch.stack((s, get("next_state")), 1))[:, 0]
        model.input_stats.update(x)
        model.delta_stats.update(y)
    for stats, mean, scale, eps in (
        (model.input_stats, model.x_mean, model.x_scale, 0.01),
        (model.delta_stats, model.y_mean, model.y_scale, 0.0001),
    ):
        mean.copy_(stats.mean)
        scale.copy_((stats.var + eps**2).sqrt())
