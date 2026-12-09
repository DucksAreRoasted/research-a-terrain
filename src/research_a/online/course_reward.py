"""TGI terrain reward on the course collision atlas, with differentiable map lookup."""

import torch
import torch.nn.functional as F

from research_a.models.rollout import heading
from research_a.online.terrain_course import BINS, BIN_SIZE, TILE_PITCH
from research_a.online.tgi_flat import FlatReward


class TerrainReward(FlatReward):
    resolution = 0.04

    def __init__(self, geo, joints):
        super().__init__(geo, joints, impact=True)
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
            h = h.masked_fill(~valid, -2.0)[None, None]
            top = F.max_pool2d(h, 13, stride=1, padding=6)
            solid = ((h > top - 0.25) & valid).float()
            dx = torch.arange(-4, 5, device=device) * self.resolution
            kernel = (-0.5 * (dx / 0.05).square()).exp()
            kernel = kernel / kernel.sum()
            smooth = F.conv2d(solid, kernel.view(1, 1, 9, 1), padding=(4, 0))
            smooth = F.conv2d(smooth, kernel.view(1, 1, 1, 9), padding=(0, 4))
            edge = F.max_pool2d(h, 3, 1, 1) + F.max_pool2d(-h, 3, 1, 1) > 0.03
            maps.append(torch.stack((h[0, 0], smooth[0, 0], edge[0, 0]), -1))
        self.maps = torch.stack(maps)

    def sample(self, xy):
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
        h, support, edge = fields.unbind(-1)
        ni, nj = uv.round().long().unbind(-1)
        nearest = self.maps[ids, ni, nj, 0]
        return (
            h.masked_fill(~valid, -2),
            nearest.masked_fill(~valid, -2),
            support * valid,
            edge * valid,
        )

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
