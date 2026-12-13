"""C-group sampler. Only independent physical evaluations can change difficulty."""

import torch

from research_a.online.continuous_course import (
    CURRENT,
    LEVELS,
    REVIEW,
    ContinuousCurriculum,
)
from research_a.terrains.geometry import KINDS

INTRO = (KINDS.index("stairs"), KINDS.index("gaps"))
HORIZONS = (8, 16, 32)


def command_offsets(u, flat):
    """Per-episode target speed and lateral bias. Steering is recomputed each tick."""
    choice, speed, lateral = u.unbind(-1)
    vx = torch.full_like(speed, 0.45)
    vx = torch.where(flat & (choice >= 0.6) & (choice < 0.85), 0.25 + 0.45 * speed, vx)
    vy = torch.where(
        flat & (choice >= 0.85) & (choice < 0.95), 0.16 * lateral - 0.08, 0.0
    )
    return torch.stack((vx.masked_fill(flat & (choice >= 0.95), 0.0), vy), -1)


def reliable_horizon(metrics):
    allowed = 0
    for h in HORIZONS:
        m = metrics.get(str(h))
        if not m or not (
            m["pairs"] >= 32
            and m["matched"] >= 32
            and m["accuracy"] >= 0.70
            and m["foot_m"] < m["hold_foot_m"]
            and m["contact_ticks"] < m["hold_contact_ticks"]
        ):
            break
        allowed = h
    return allowed


class UnifiedCurriculum(ContinuousCurriculum):
    def __init__(self, atlas, device):
        super().__init__(atlas, device)
        self.mixed = False
        self.flat_failures = 0
        self.fpm_ready = False
        self.horizons = torch.zeros(len(KINDS) + 1, device=device, dtype=torch.long)
        self.evaluations = 0

    def sample(self, n, generator):
        u = torch.rand(n, 4, device=self.current.device, generator=generator)
        if self.mixed:
            group = (u[:, 0] * len(KINDS)).long()
            level = self.current[group]
            # Retain flat and easier terrain even when all groups advance.
            review = (u[:, 2] * level).long()
            level = torch.where(u[:, 1] < 0.20, review, level)
            level = level.masked_fill(u[:, 1] < 0.10, 0)
        else:
            group = torch.where(u[:, 0] < 0.5, INTRO[0], INTRO[1])
            level = torch.where(u[:, 1] < 0.10, self.current[group], 0)
        if not self.unlocked:
            level.zero_()
        role = torch.where(level == self.current[group], CURRENT, REVIEW)
        variant = (u[:, 3] * self.tiles.shape[2]).long()
        return (
            self.tiles[group, level, variant],
            group,
            level,
            role,
            torch.zeros_like(group, dtype=torch.bool),
            self.epoch[group],
        )

    def record(self, group, level, role, local, epoch, passed):
        # Count stochastic episodes for reporting only.
        idx = ((group * LEVELS + level) * 4 + role) * 2 + local.long()
        self.totals.view(-1, 2).index_add_(
            0, idx, torch.stack((torch.ones_like(group), passed.long()), 1)
        )

    def assess(self, flat, obstacles):
        """Two disjoint seeded batches per checkpoint, evaluated before any promotion."""
        if len(flat) != 2 or flat[0]["seed"] == flat[1]["seed"]:
            raise ValueError("Two independent flat batches required")
        self.evaluations += 1
        self.horizons.zero_()
        self.horizons[0] = min(reliable_horizon(b["wm"]) for b in flat)
        self.fpm_ready = all(
            b["fpm"]["worlds"] >= 32 and b["fpm"]["error_m"] < b["fpm"]["nominal_m"]
            for b in flat
        )
        self.flat_last = [
            sum(b[k] for b in flat) / 2
            for k in ("joint_success", "distance_m", "speed_mae_mps")
        ]
        self.streak = 0
        for b in flat:
            ok = (
                b["episodes"] >= 128
                and b["joint_success"] >= 0.80
                and b["distance_m"] >= 1.50
                and b["speed_mae_mps"] <= 0.20
            )
            self.streak = self.streak + 1 if ok else 0
        if self.streak < 2:
            self.flat_failures += 1
            if self.flat_failures >= 2:
                self.unlocked = False
            return
        self.flat_failures = 0
        if not self.unlocked:
            self.unlocked = True
            for g in INTRO:
                self.current[g].clamp_min_(1)
            return
        for key, batches in obstacles.items():
            g = KINDS.index(key)
            if (
                len(batches) != 2
                or batches[0]["seed"] == batches[1]["seed"]
                or any(
                    b["level"] != int(self.current[g]) or b["episodes"] < 128
                    for b in batches
                )
            ):
                raise ValueError("Unpaired or stale obstacle assessment")
            self.windows[g] += 2
            wins = min(b["stable_pass"] for b in batches)
            if wins >= 0.80 and self.current[g] < LEVELS - 1:
                self.current[g] += 1
                self.epoch[g] += 1
            elif max(b["stable_pass"] for b in batches) < 0.40 and self.current[g] > 1:
                self.current[g] -= 1
                self.epoch[g] += 1
            else:
                self.horizons[g + 1] = min(reliable_horizon(b["wm"]) for b in batches)
        if not self.mixed and all(self.current[g] >= 2 for g in INTRO):
            self.mixed = True
            self.current.clamp_min_(1)
