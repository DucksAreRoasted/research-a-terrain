"""M6 difficulty allocation and causal replay of obstacle approaches."""

import torch

from research_a.online.continuous_course import (
    CHALLENGE,
    CURRENT,
    FULL,
    LEVELS,
    REVIEW,
    ContinuousCurriculum,
)

HARD = 16
MAX_LEVEL = LEVELS - 1


class M6Curriculum(ContinuousCurriculum):
    benchmark_level = None

    def record(self, *args):
        super().record(*args)
        if self.benchmark_level is not None:
            self.current.fill_(self.benchmark_level)

    def sample(self, n, generator):
        # Separate gates per family. Leave the inherited promotion test unchanged.
        u = torch.rand(n, 6, device=self.current.device, generator=generator)
        group = (u[:, 0] * len(self.tiles)).long()
        current = self.current[group]
        ramp = ((current.float() - 4) / 8).clamp(0, 1)
        # Review 15%, current 60->50%, next 20->10%, bridge 0->10%, max 5->15%.
        r = u[:, 1]
        role = torch.full_like(group, CURRENT)
        role.masked_fill_(r < 0.15, REVIEW)
        role.masked_fill_(r >= 0.75 - 0.10 * ramp, CHALLENGE)
        role.masked_fill_(r >= 0.95 - 0.10 * ramp, FULL)
        review = (u[:, 2] * current).long()
        level = torch.where(role == REVIEW, review, current)
        next_level = (current + 1).clamp_max(MAX_LEVEL)
        # Spread the bridge across all skipped levels. As the frontier rises,
        # collapse the interval onto the last sub-maximal level or the maximum.
        low = (current + 2).clamp_max(MAX_LEVEL - 1)
        bridge = low + (u[:, 5] * (MAX_LEVEL - low)).long()
        challenge = torch.where(
            r >= 0.95 - 0.20 * ramp, bridge.maximum(next_level), next_level
        )
        level = torch.where(role == CHALLENGE, challenge, level)
        level.masked_fill_(role == FULL, MAX_LEVEL)
        if self.flat_only or not self.unlocked:
            level.zero_()
            role.fill_(CURRENT)
        variant = (u[:, 3] * self.tiles.shape[2]).long()
        return (
            self.tiles[group, level, variant],
            group,
            level,
            role,
            u[:, 4] < 0.20,
            self.epoch[group],
        )


class ObstacleReplay:
    """Keep at least 7/8 uniform. Extra candidates never inspect future outcomes."""

    def __init__(self, replay, env):
        self.replay = replay
        tiles = env.curriculum.tiles
        self.hard = torch.zeros(tiles.numel(), dtype=torch.bool, device=tiles.device)
        self.hard[tiles[:, HARD:]] = True
        self.origin_x = env.tile_origins[:, 0]
        self.counts = tiles.new_zeros((2, 3))

    def in_zone(self, tick, world):
        data = self.replay.data
        slot = tick % self.replay.capacity
        tile = data["tile"][slot, world]
        x = data["state"][slot, world, 0] - self.origin_x[tile]
        return self.hard[tile] & (x >= 1.25) & (x <= 6.4)

    @torch.no_grad()
    def sample(self, batch_size, *, generator, starts_only=False):
        pair = self.replay.sample_indices(
            2 * batch_size, generator=generator, starts_only=starts_only
        )
        if pair is None:
            return None
        mask = self.in_zone(*pair)
        original, extra = mask.chunk(2)
        k = batch_size // 8
        # The extra half is independent of the uniform half. Keep the original
        # item whenever no eligible obstacle candidate exists.
        score, idx = extra.int().topk(k)
        use = score.bool() & ~original[batch_size - k :]
        choose = torch.arange(batch_size, device=mask.device)
        choose[batch_size - k :] = torch.where(
            use, idx + batch_size, choose[batch_size - k :]
        )
        self.counts[int(starts_only)] += torch.stack(
            (original.sum(), mask[choose].sum(), idx.new_full((), batch_size))
        )
        return self.replay.read(
            pair[0][choose], pair[1][choose], starts_only=starts_only
        )

    def metrics(self):
        values = self.counts.tolist()
        self.counts.zero_()
        return {
            f"{name}_hard_zone": {"uniform": a, "selected": b, "total": n}
            for name, (a, b, n) in zip(("wm", "actor"), values, strict=True)
        }
