"""TGI terrain reward on the course collision atlas, with differentiable map lookup."""

import math

import torch
import torch.nn.functional as F

from research_a.models.rollout import heading, mv
from research_a.terrains.geometry import BOTTOM
from research_a.online.course_grid import BINS, BIN_SIZE, TILE_PITCH
from research_a.online.tgi_flat import FlatReward
from research_a.robots.g1 import CONTROL_DT


def support_margin_cost(heights, contact, prior_age):
    """Padded 7 x 5 footprint, ordered heel to toe. Age counts prior loaded ticks."""
    # Continuous height compatibility, half credit at 3 cm. A narrow strip of
    # support must not hide an unsupported heel or toe behind a good average.
    dz = (heights - heights[..., 17:18]) / .03
    support = (1 + dz.square().square()).reciprocal().unflatten(-1, (7, 5))
    coverage = support.mean((-2, -1))
    ends = torch.stack((support[..., :2, :].mean((-2, -1)),
                        support[..., -2:, :].mean((-2, -1))), -1)
    deficit = (.8 - coverage).relu().square() + (.6 - ends).relu().square().mean(-1)
    # Keep a touchdown signal even with immediate bootstrapping. Avoid paying
    # the policy for lowering its predicted contact probability.
    phase = torch.where(prior_age < 2, .5, torch.where(prior_age < 8, 1., .25))
    return (deficit * contact.detach() * phase).sum(-1)


class TerrainReward(FlatReward):
    resolution = 0.04

    def __init__(self, geo, joints, *, tgi=False):
        super().__init__(geo, joints, impact=True)
        self.tgi = tgi
        self.rims = None
        self.margin_weight = 0.
        self.touchdown_delay = 0
        self.recovery_weight = 0.0
        self.void_height = BOTTOM if tgi else -2.0
        surface = geo.terrain
        self.columns = surface.columns
        self.size = round(BINS * BIN_SIZE / self.resolution) + 1
        device = self.default.device
        axis = torch.arange(self.size, device=device) * self.resolution
        xy = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1)
        maps = []
        for tile in range(surface.count):
            origin = xy.new_tensor(divmod(tile, self.columns)) * TILE_PITCH
            h, valid = surface.query(xy + origin)
            h = h.masked_fill(~valid, self.void_height)[None, None]
            safe = valid & (h[0, 0] > BOTTOM + 1e-5)
            top = F.max_pool2d(h, 13, stride=1, padding=6)
            solid = ((h > top - 0.25) & safe).float()
            dx = torch.arange(-4, 5, device=device) * self.resolution
            kernel = (-0.5 * (dx / 0.05).square()).exp()
            kernel = kernel / kernel.sum()
            smooth = F.conv2d(solid, kernel.view(1, 1, 9, 1), padding=(4, 0))
            smooth = F.conv2d(smooth, kernel.view(1, 1, 1, 9), padding=(0, 4))
            edge = F.max_pool2d(h, 3, 1, 1) + F.max_pool2d(-h, 3, 1, 1) > 0.03
            fields = [h[0, 0], smooth[0, 0], edge[0, 0]]
            if tgi:
                fields.append((~safe).float())
            maps.append(torch.stack(fields, -1))
        self.maps = torch.stack(maps)

        if tgi:
            def rect(x, y):
                return torch.stack(torch.meshgrid(torch.linspace(*x, device=device),
                                    torch.linspace(*y, device=device), indexing="ij"), -1).reshape(-1, 2)
            self.value_grid = rect((-.5, .9, 8), (-.4, .4, 5))
            self.hole_grid = rect((-.3, .3, 5), (-.3, .3, 5))
            self.base_grid = rect((-.3, .9, 7), (-.4, .4, 5))
            self.foot_grid = rect((-.1, .1, 5), (-.04, .04, 3))
            self.margin_grid = rect((-.125, .125, 7), (-.065, .065, 5))

    def _coordinates(self, xy):
        grid = (xy / TILE_PITCH).floor().long()
        ids = grid[..., 0] * self.columns + grid[..., 1]
        uv = (xy - grid * TILE_PITCH) / self.resolution
        valid = (
            (grid >= 0).all(-1)
            & (grid[..., 1] < self.columns)
            & (ids < len(self.maps))
            & (uv <= self.size - 1).all(-1)
        )
        ids = ids.clamp(0, len(self.maps) - 1)
        uv = uv.clamp(0, self.size - 1)
        return ids, uv, valid

    def nearest_height(self, xy):
        """Actor scans only consume the nearest height, without interpolated reward fields."""
        ids, uv, valid = self._coordinates(xy)
        i, j = uv.round().long().unbind(-1)
        return self.maps[ids, i, j, 0].masked_fill(~valid, self.void_height)

    def sample(self, xy, *, all_fields=False):
        ids, uv, valid = self._coordinates(xy)
        ij = uv.long().clamp(max=self.size - 2)
        i, j = ij.unbind(-1)
        u, v = (uv - ij).unsqueeze(-1).unbind(-2)
        low = torch.lerp(self.maps[ids, i, j], self.maps[ids, i, j + 1], v)
        high = torch.lerp(self.maps[ids, i + 1, j], self.maps[ids, i + 1, j + 1], v)
        fields = torch.lerp(low, high, u)
        if all_fields:
            return fields[..., 0].masked_fill(~valid, self.void_height), fields[..., 3] * valid
        h, support, edge = fields[..., :3].unbind(-1)
        ni, nj = uv.round().long().unbind(-1)
        nearest = self.maps[ids, ni, nj, 0]
        return (
            h.masked_fill(~valid, self.void_height),
            nearest.masked_fill(~valid, self.void_height),
            support * valid,
            edge * valid,
        )

    def margins(self, state):
        p, r = state[:2]
        feet, _ = self.geo.feet(state)
        xy = p[:, None, :2] + self.hole_grid @ heading(r)[:, :2, :2].mT
        h, pit = self.sample(torch.cat((xy, feet[..., :2]), 1), all_fields=True)
        nearby = h[:, :25]
        highest = nearby.gather(1, nearby.detach().argmax(1, keepdim=True)).squeeze(1)
        return p[:, 2] - nearby[:, 12], p[:, 2] - highest, feet[..., 2] - h[:, 25:], pit[:, 25:]

    def termination(self, state, *, soft, reasons=None):
        height, margin, clearance, pit = self.margins(state)
        upright = state[1][:, 2, 2] - math.cos(.7)
        if soft:
            alive = (upright / .03).sigmoid() * ((height - .3) / .02).sigmoid()
            alive = alive * ((margin - .3) / .02).sigmoid()
            # The generic prod backward inspects zeros on the host during graph capture.
            safe = 1 - pit * ((.05 - clearance) / .02).sigmoid()
            return 1 - alive * (safe[:, 0] * safe[:, 1])
        tilted = upright < 0
        low = height < .3
        near_high_ground = margin < .3
        in_pit = ((pit > .5) & (clearance < .05)).any(1)
        if reasons is not None:
            reasons.update(tilt=tilted, low=low, nearby_height=near_high_ground, pit=in_pit)
        return tilted | low | near_high_ground | in_pit

    def rising_edge_reward(self, state, following, contact):
        """Reward forward swing above a nearby riser, with no bonus at rest."""
        foot = self.geo.feet(state)[0]
        end = self.geo.feet(following)[0]
        # All directed courses travel along world +x. Ignore pit floors.
        offsets = foot.new_tensor([[0., 0.], [.08, 0.], [.16, 0.], [.24, 0.]])
        heights = self.sample(foot[..., None, :2] + offsets)[0]
        ground = heights[..., 0]
        top = heights.amax(-1)
        rise = ((top-ground-.015)/.05).clamp(0, 1) * (ground > BOTTOM+.01)
        swing = 1-contact.float().clamp(0, 1)
        forward = ((end[..., 0]-foot[..., 0])/.025).clamp(0, 1)
        clearance = torch.tanh((end[..., 2]-top-.015)/.05)
        return .08 * (rise * swing * forward * clearance).sum(-1)

    def critic_features(self, state, contact, command):
        p, r, q, v, w, dq = state
        yaw = heading(r)
        tilt = yaw.mT @ r
        feet, orientation = self.geo.feet(state)
        base_xy = p[:, None, :2] + self.base_grid @ yaw[:, :2, :2].mT
        value_xy = p[:, None, :2] + self.value_grid @ yaw[:, :2, :2].mT
        sole_xy = feet[:, :, None, :2] + self.foot_grid @ heading(orientation)[..., :2, :2].mT
        xy = torch.cat((p[:, None, :2], base_xy, sole_xy.flatten(1, 2), value_xy), 1)
        h, _ = self.sample(xy, all_fields=True)
        center, base, sole, scan = h.split((1, 35, 30, 40), dim=1)
        sole = sole.reshape(-1, 2, 15)
        foot_h = sole[:, :, 7]
        return torch.cat((tilt[:, :, 0], tilt[:, :, 1], mv(r.mT, v), w, q, dq,
                          p[:, 2:3] - center, (base - center).clamp(-1, 1), feet[..., 2] - foot_h,
                          (sole - foot_h[..., None]).clamp(-1, 1).flatten(1), contact.float(),
                          ((feet - p[:, None]) @ yaw).flatten(1), command,
                          (p[:, 2:3] - scan - .75).clamp(-1, 1)), 1)

    def enable_hiking(self, model, atlas, *, radius=.05, weight=4.):
        import numpy as np
        from research_a.online.hiking_edges import EdgeIndex, exposed_rims, foot_volume
        if weight < 0 or not math.isfinite(weight):
            raise ValueError("Expected a finite nonnegative edge weight")
        lines = np.concatenate([exposed_rims(parts) + origin
                                for (parts, _), origin in zip(atlas.tiles, atlas.origins, strict=True)])
        self.rims = EdgeIndex(lines, self.default.device, radius=radius)
        self.volume = self.default.new_tensor(foot_volume(model))
        self.edge_weight = weight

    def hiking_reward(self, motion):
        from research_a.robots.g1 import CONTROL_DT
        center, rotation, velocity, angular, _ = motion
        offset = self.volume @ rotation.mT
        points = center.unsqueeze(-2) + offset
        point_velocity = velocity.unsqueeze(-2) + torch.linalg.cross(angular.unsqueeze(-2), offset)
        depth = self.rims.depth(points)
        speed = torch.linalg.vector_norm(point_velocity, dim=-1)
        return -CONTROL_DT * self.edge_weight * (depth * (speed + 1e-3)).sum((-1, -2))

    def score(self, state, cmd, contact, target, previous, forces, *, terms=None, prior_age=None):
        motion = self.foot_motion(state) if self.rims is not None else None
        foot, orient = self.geo.feet(state) if motion is None else motion[:2]
        xy = foot[..., None, :2] + self.grid @ heading(orient)[..., :2, :2].mT
        height, nearest, support, edge = self.sample(xy)
        center = self.grid.shape[0] // 2
        rel = (height - height[..., center : center + 1]).clamp(-1, 1)
        exact = (nearest - nearest[..., center : center + 1]).clamp(-1, 1)
        rel = rel + (exact - rel).detach()
        missing = ((rel.abs() - 0.03) / 0.01).sigmoid().mean(-1)
        terrain = height, missing + 1 - support.mean(-1), edge.mean(-1) if motion is None else None
        reward = self(state, cmd, contact, target, previous, forces, terrain, terms=terms, motion=motion)
        if prior_age is not None and self.margin_weight:
            padded = foot[..., None, :2] + self.margin_grid @ heading(orient)[..., :2, :2].mT
            heights = self.sample(padded, all_fields=True)[0]
            margin = -CONTROL_DT * self.margin_weight * support_margin_cost(heights, contact, prior_age)
            reward = reward + margin
            if terms is not None:
                terms["support_margin"] = margin
        if motion is not None:
            penalty = self.hiking_reward(motion)
            reward = reward + penalty
            if terms is not None:
                terms["hiking_edge"] = penalty
        return reward, missing


def touchdown_event(before, after, missing):
    with torch.no_grad():
        return (after * (1 - before.float()) * missing).amax(-1) > 0.3
