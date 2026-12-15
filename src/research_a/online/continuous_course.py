"""Geometry and independent, provenance-aware promotion for the from-scratch course."""

from dataclasses import replace

import numpy as np
import torch

from research_a.terrains.geometry import KINDS, slab
from research_a.terrains.library import generate_patch

LEVELS = 21
WINDOW = 128
REVIEW, CURRENT, CHALLENGE, FULL = range(4)


def scaled_spec(cfg, level):
    if not 0 <= level < LEVELS:
        raise ValueError("Invalid course level")
    return replace(cfg, profile=f"continuous/{level}/{cfg.profile}")


def scaled_patch(cfg):
    _, level, profile = cfg.profile.split("/", 2)
    scale = int(level) / (LEVELS - 1)
    if profile == "m6":
        from research_a.online.m6_course import terrain
        return terrain(cfg, scale)
    base_profile = "random_boxes_v2" if profile == "random_boxes_v2_legacy" else profile
    parts, spawn = generate_patch(replace(cfg, profile=base_profile))
    if scale == 1:
        return parts, spawn
    if scale == 0:
        return [slab(0, 8, 0, 8)], spawn
    for part in parts:
        part.top = part.top.copy()
        part.top[:, 2] *= scale
    if cfg.kind == "gaps":
        # Adjacent slabs separated by a gap expand equally into it.
        for left, right in zip(parts[2::2], parts[3::2], strict=True):
            a, b = left.top[:, 0].max(), right.top[:, 0].min()
            shift = (b - a) * (1 - scale) / 2
            left.top[left.top[:, 0] == a, 0] += shift
            right.top[right.top[:, 0] == b, 0] -= shift
    elif cfg.kind == "stepping_stones":
        # Recover cell boundaries from the exact half-clearance used by library_v1.
        expand = (0.05 + 0.20 * cfg.difficulty) * (1 - scale) / 2
        for part in parts[2:]:
            xy = part.top[:, :2]
            xy += np.sign(xy - xy.mean(0)) * expand
    elif cfg.kind == "random_boxes" and profile != "m5_chicane":
        # A seeded nested subset adds obstacles without moving existing ones.
        boxes = parts[3:]
        order = np.random.default_rng(cfg.seed).permutation(len(boxes))
        if profile == "random_boxes_v2":
            # Keep the first crossing even at level 1. Add the other crossings
            # in travel order, then fill the remaining area in seeded order.
            center = spawn[1]
            crossings = sorted(
                (i for i, b in enumerate(boxes) if b.top[:, 1].min() <= center <= b.top[:, 1].max()),
                key=lambda i: boxes[i].top[:, 0].min(),
            )
            order = crossings + [i for i in order if i not in crossings]
        keep = set(order[: int(np.ceil(scale * len(boxes)))])
        parts = parts[:3] + [box for i, box in enumerate(boxes) if i in keep]
    return parts, spawn


def expand_specs(specs, *, center_first=True):
    for name, cfg in specs:
        # Pre-change v2 checkpoints used a uniform subset at intermediate levels.
        if not center_first and cfg.profile == "random_boxes_v2":
            cfg = replace(cfg, profile="random_boxes_v2_legacy")
        for level in range(LEVELS):
            yield f"{name}_level{level:02d}", scaled_spec(cfg, level)


class ContinuousCurriculum:
    """Use only full-start CURRENT trials from the current promotion epoch."""

    def __init__(self, atlas, device, *, flat_only=False):
        self.flat_only = flat_only
        groups = [[[] for _ in range(LEVELS)] for _ in KINDS]
        for i, (_, cfg) in enumerate(atlas.specs):
            groups[KINDS.index(cfg.kind)][int(cfg.profile.split("/")[1])].append(i)
        if len({len(ids) for g in groups for ids in g}) != 1 or not groups[0][0]:
            raise ValueError(
                "Need the same positive number of layouts per family and level"
            )
        self.tiles = torch.tensor(groups, device=device)
        self.current = torch.zeros(len(KINDS), dtype=torch.long, device=device)
        self.epoch = torch.zeros_like(self.current)
        self.count = torch.zeros_like(self.current)
        self.outcomes = torch.zeros_like(self.current)
        self.unlocked = False
        self.streak = 0
        self.flat_pending = torch.empty((0, 3), device=device)
        self.flat_last = None
        self.windows = torch.zeros_like(self.current)
        self.totals = torch.zeros(
            (len(KINDS), LEVELS, 4, 2, 2), dtype=torch.long, device=device
        )
        self.partial_totals = False

    def sample(self, n, generator):
        u = torch.rand(n, 5, device=self.current.device, generator=generator)
        group = (u[:, 0] * len(KINDS)).long()
        role = (u[:, 1, None] >= u.new_tensor([0.2, 0.8, 0.95])).sum(1)
        current = self.current[group]
        review = (u[:, 2] * current.clamp_min(1)).long()
        level = torch.where(role == REVIEW, review, current)
        level = torch.where(
            role == CHALLENGE, (current + 1).clamp_max(LEVELS - 1), level
        )
        level = torch.where(role == FULL, LEVELS - 1, level)
        if self.flat_only:
            level.zero_()
        variant = (u[:, 3] * self.tiles.shape[2]).long()
        return (
            self.tiles[group, level, variant],
            group,
            level,
            role,
            u[:, 4] < 0.2,
            self.epoch[group],
        )

    def gait(self, observations):
        if not len(observations):
            return
        self.flat_pending = torch.cat((self.flat_pending, observations))
        while len(self.flat_pending) >= WINDOW:
            mean = self.flat_pending[:WINDOW].mean(0)
            self.flat_pending = self.flat_pending[WINDOW:].clone()
            alive, distance, error = self.flat_last = mean.tolist()
            self.streak = (
                self.streak + 1
                if alive >= 0.8 and distance >= 1.5 and error <= 0.20 + 1e-7
                else 0
            )
            if self.streak >= 2 and not (self.unlocked or self.flat_only):
                self.unlocked = True
                self.epoch += 1

    def record(self, group, level, role, local, epoch, passed):
        if not len(group):
            return
        idx = ((group * LEVELS + level) * 4 + role) * 2 + local.long()
        self.totals.view(-1, 2).index_add_(
            0, idx, torch.stack((torch.ones_like(group), passed.long()), 1)
        )
        if self.flat_only or not self.unlocked:
            return
        keep = (
            (role == CURRENT)
            & ~local
            & (epoch == self.epoch[group])
            & (level == self.current[group])
        )
        for g in range(len(KINDS)):
            results = passed[keep & (group == g)]
            offset = 0
            while offset < len(results):
                n = min(WINDOW - int(self.count[g]), len(results) - offset)
                self.outcomes[g] += results[offset : offset + n].long().sum()
                self.count[g] += n
                offset += n
                if self.count[g] < WINDOW:
                    break
                wins = int(self.outcomes[g])
                before = int(self.current[g])
                delta = int(5 * wins >= 4 * WINDOW) - int(5 * wins < 2 * WINDOW)
                after = min(LEVELS - 1, max(0, before + delta))
                self.windows[g] += 1
                self.count[g] = self.outcomes[g] = 0
                if before != after:
                    self.current[g] = after
                    self.epoch[g] += 1
                    break

    def report(self):
        roles = ("review", "current", "challenge", "full")
        rows = []
        for g, level, role, local in self.totals[..., 0].nonzero().tolist():
            attempts, passed = self.totals[g, level, role, local].tolist()
            rows.append(
                dict(
                    kind=KINDS[g],
                    level=level,
                    role=roles[role],
                    local=bool(local),
                    attempts=attempts,
                    passed=passed,
                )
            )
        return dict(partial=self.partial_totals, rows=rows)

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != "tiles"}

    def load_state_dict(self, state):
        if self.state_dict().keys() - state.keys() == {"totals", "partial_totals"}:
            state = dict(
                state, totals=torch.zeros_like(self.totals), partial_totals=True
            )
        if state.keys() != self.state_dict().keys():
            raise ValueError("Incomplete course state")
        for k, v in state.items():
            setattr(self, k, v.to(self.tiles.device) if torch.is_tensor(v) else v)


def capsule_probes(model, initial):
    """Sample the lower envelope of each actual collision rail in the reset pose."""
    import mujoco
    from research_a.robots.g1 import FEET_NAMES

    data = mujoco.MjData(model)
    data.qpos[:] = initial
    data.qpos[:2] = 0.0
    mujoco.mj_fwdPosition(model, data)
    probes = []
    for name in FEET_NAMES:
        ids = np.flatnonzero(
            (model.geom_bodyid == model.site(name).bodyid[0])
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)
            & (model.geom_contype != 0)
        )
        assert len(ids) == 7
        for i in ids:
            radius, half = model.geom_size[i, :2]
            probes.extend(
                data.geom_xpos[i]
                + np.linspace(-half, half, 21)[:, None]
                * data.geom_xmat[i].reshape(3, 3)[:, 2]
                - [0, 0, radius]
            )
    return np.asarray(probes)


def local_starts(surface, origins, probes=None):
    """Find near-level launch surfaces under both feet, including the approach."""
    device = origins.device
    xy = torch.cartesian_prod(
        torch.linspace(1.35, 6.85, 45, device=device),
        torch.linspace(3.6, 4.4, 9, device=device),
    )
    footprint = torch.cartesian_prod(
        torch.linspace(-0.13, 0.17, 9, device=device),
        torch.linspace(-0.16, 0.16, 9, device=device),
    )
    choices = []
    for origin in origins:
        heights, valid = surface.walkable(origin[:2] + xy[:, None] + footprint)
        safe = valid.all(1) & ((heights.amax(1) - heights.amin(1)) <= 0.025)
        candidates = torch.cat((xy, heights.amax(1, keepdim=True)), 1)[safe]
        if probes is not None:
            # Narrow cracks can fall between coarse grid samples. Verify the
            # actual sole rails, leaving 3 mm for the curved capsule on slopes.
            points = origin + candidates[:, None] + probes
            ground, ok = surface.walkable(points[..., :2])
            gap = points[..., 2] - ground
            valid = ok.all(1) & ((ground.amax(1) - ground.amin(1)) <= 0.025)
            candidates[:, 2] += (0.003 - gap.amin(1)).clamp_min(0.0)
            candidates = candidates[valid]
        if not len(candidates):
            raise ValueError("No valid local start")
        choices.append(
            candidates[
                torch.linspace(0, len(candidates) - 1, 64, device=device).round().long()
            ]
        )
    return torch.stack(choices)
