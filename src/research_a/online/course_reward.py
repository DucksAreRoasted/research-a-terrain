"""TGI terrain reward on the course collision atlas, with differentiable map lookup."""

import math

import torch
import torch.nn.functional as F

from research_a.models.rollout import heading, mv
from research_a.terrains.geometry import BOTTOM
from research_a.online.terrain_course import BINS, BIN_SIZE, TILE_PITCH
from research_a.online.tgi_flat import FlatReward


class TerrainReward(FlatReward):
    resolution = 0.04

    def __init__(self, geo, joints, *, tgi=False):
        super().__init__(geo, joints, impact=True)
        self.tgi = tgi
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
            top = F.max_pool2d(h, 13, stride=1, padding=6)
            solid = ((h > top - 0.25) & valid).float()
            dx = torch.arange(-4, 5, device=device) * self.resolution
            kernel = (-0.5 * (dx / 0.05).square()).exp()
            kernel = kernel / kernel.sum()
            smooth = F.conv2d(solid, kernel.view(1, 1, 9, 1), padding=(4, 0))
            smooth = F.conv2d(smooth, kernel.view(1, 1, 1, 9), padding=(0, 4))
            edge = F.max_pool2d(h, 3, 1, 1) + F.max_pool2d(-h, 3, 1, 1) > 0.03
            fields = [h[0, 0], smooth[0, 0], edge[0, 0]]
            if tgi:
                fields.append((~valid).float())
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

    def sample(self, xy, *, all_fields=False):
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

    def termination(self, state, *, soft):
        height, margin, clearance, pit = self.margins(state)
        upright = state[1][:, 2, 2] - math.cos(.7)
        if soft:
            alive = (upright / .03).sigmoid() * ((height - .3) / .02).sigmoid()
            alive = alive * ((margin - .3) / .02).sigmoid()
            return 1 - alive * (1 - pit * ((.05 - clearance) / .02).sigmoid()).prod(1)
        return (upright < 0) | (height < .3) | (margin < .3) | ((pit > .5) & (clearance < .05)).any(1)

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

    def score(self, state, cmd, contact, target, previous, forces):
        foot, orient = self.geo.feet(state)
        xy = foot[..., None, :2] + self.grid @ heading(orient)[..., :2, :2].mT
        height, nearest, support, edge = self.sample(xy)
        center = self.grid.shape[0] // 2
        rel = (height - height[..., center : center + 1]).clamp(-1, 1)
        exact = (nearest - nearest[..., center : center + 1]).clamp(-1, 1)
        rel = rel + (exact - rel).detach()
        missing = ((rel.abs() - 0.03) / 0.01).sigmoid().mean(-1)
        terrain = height, missing + 1 - support.mean(-1), edge.mean(-1)
        reward = self(state, cmd, contact, target, previous, forces, terrain)
        return reward, missing


def touchdown_event(before, after, missing):
    with torch.no_grad():
        return (after * (1 - before.float()) * missing).amax(-1) > 0.3
