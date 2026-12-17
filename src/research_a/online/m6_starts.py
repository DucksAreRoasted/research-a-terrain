"""Bounded physical mid-stride pool. No observations cross episode boundaries."""

import torch

from research_a.online.m6_curriculum import HARD, M6Curriculum


class MidStride:
    def __init__(self, env):
        self.valid = torch.zeros_like(env.omni)
        self.contacts = torch.zeros(
            (env.num_envs, 2), device=env.device, dtype=torch.bool
        )
        self.used = env.steps.new_zeros(())
        self.saved = []

    @staticmethod
    def fields(env):
        return (
            env.qpos,
            env.qvel,
            env.ctrl,
            env.route,
            env.tile,
            env.assignment,
            env.origins,
            *env.draw,
        )

    def capture(self, env, contacts, ended):
        xy = env.qpos[:, :2] - env.origins[:, :2]
        ok = (
            ~env.omni
            & ~env.draw[3]
            & ~ended
            & (env.draw[1] > 0)
            & (xy[:, 0] > 1.45)
            & (xy[:, 0] < 6.55)
            & ((xy[:, 1] - 4).abs() < 2.8)
            & (env.qvel[:, :2].norm(dim=1) > 0.1)
            & contacts.any(1)
            & (env.qpos[:, 4:6].square().sum(1) < 0.06)
        )
        self.valid.copy_(ok)
        self.saved = [x.clone() for x in self.fields(env)]
        self.saved[3][:, 7] += self.saved[3][:, 6] * env.steps * 0.02
        self.saved[3][:, 10] -= env.steps * 0.02
        self.saved_contacts = contacts.clone()

    def restore(self, env, ids):
        if not self.saved:
            return
        # Only replace terrain trials, never omni starts. Prefer a valid sample
        # from four independent candidates to avoid synchronous pool compaction.
        candidates = torch.randint(
            env.num_envs, (len(ids), 4), device=ids.device, generator=env.rng
        )
        valid = self.valid[candidates]
        source = candidates.gather(1, valid.long().argmax(1, keepdim=True)).flatten()
        use = (
            ~env.omni[ids]
            & valid.any(1)
            & (torch.rand(len(ids), device=ids.device, generator=env.rng) < 0.30)
        )
        if isinstance(getattr(env, "curriculum", None), M6Curriculum):
            # Do not overwrite a difficult draw with an unrelated easier state.
            # Hard snapshots can still replace ordinary starts.
            use &= env.draw[1][ids] < HARD
        self.used += use.sum()
        dest = ids[use]
        src = source[use]
        for field, old in zip(self.fields(env), self.saved, strict=True):
            field[dest] = old[src]
        env.draw[3][dest] = True
        env.spawn_xy[dest] = env.qpos[dest, :2]
        env.cold.explore[dest] = False
        self.contacts[ids] = False
        self.contacts[dest] = self.saved_contacts[src]
