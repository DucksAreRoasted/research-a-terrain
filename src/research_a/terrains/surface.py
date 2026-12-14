"""Continuous height reference for the generated terrain polygons."""
import numpy as np

from research_a.terrains.generator import generate


class Surface:
    def __init__(self, cfg):
        self.parts, self.spawn = generate(cfg)
        self.start = self.parts[0].top[:, 0].max() - self.spawn[0]
        self.end = self.parts[1].top[:, 0].min() - self.spawn[0]

    def sample(self, xy):
        shape = xy.shape[:-1]
        points = xy.reshape(-1, 2) + self.spawn[:2]
        order = points[:, 0].argsort()
        points = points[order]
        x, y = points.T
        height = np.full(len(x), -np.inf)
        for part in self.parts:
            v = part.top
            i, j = np.searchsorted(x, [v[:,0].min()-1e-10, v[:,0].max()+1e-10])
            selected = i + np.flatnonzero((y[i:j] >= v[:,1].min()-1e-10) & (y[i:j] <= v[:,1].max()+1e-10))
            if not len(selected):
                continue
            edges = np.roll(v, -1, axis=0)-v
            dx = x[selected,None]-v[:,0]
            dy = y[selected,None]-v[:,1]
            selected = selected[np.all(edges[:,0]*dy - edges[:,1]*dx >= -1e-10, axis=1)]
            n = np.cross(edges[0], edges[1])
            z = v[0,2] - (points[selected]-v[0,:2]) @ n[:2]/n[2]
            height[selected] = np.maximum(height[selected],z)
        out = np.empty_like(height)
        out[order] = np.where(np.isfinite(height), height, np.nan)
        return out.reshape(shape)

    def zone(self, xy):
        return ((xy[...,0] >= self.start) & (xy[...,0] <= self.end)
                & (abs(xy[...,1]) < self.spawn[1]))
