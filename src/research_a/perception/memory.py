"""Sparse height history for the baseline sensor replay."""
import numpy as np

from research_a.simulation.sensors import CAMERA_HZ

CELL = 0.025
MAX_AGE = 2.0
DT = 1 / CAMERA_HZ


def window(x, y):
    return np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)


FRONT = window(np.linspace(.45, 1.65, 7), np.linspace(-.32, .32, 5))
FEET = window(np.linspace(-.20, .20, 5), [-.12, 0., .12])


class TerrainMemory:
    def __init__(self, *, max_age_steps=None, cell_size=CELL):
        self.cell_size = cell_size
        self.max_age_steps = max_age_steps
        self.cells = {}

    def cutoff(self, t, control_step):
        if self.max_age_steps is None:
            return t - MAX_AGE, t
        if control_step is None:
            raise ValueError("A control step is required for a step-based map")
        return control_step - self.max_age_steps, control_step

    def update(self, points, t, control_step=None):
        cutoff, stamp = self.cutoff(t, control_step)
        self.cells = {key: entry for key, entry in self.cells.items() if entry[2] >= cutoff}
        bins = np.floor(points[:, :2] / self.cell_size).astype(int)
        keys, index = np.unique(bins, axis=0, return_inverse=True)
        # Highest surface per fine cell per frame. A vertical riser may share a cell.
        heights = np.full(len(keys), -np.inf)
        np.maximum.at(heights, index, points[:, 2])
        for key, h in zip(keys, heights):
            self.cells[tuple(key)] = (h, t, stamp)

    def sample(self, xy, t, control_step=None):
        cutoff, _ = self.cutoff(t, control_step)
        bins = np.floor(xy.reshape(-1, 2) / self.cell_size).astype(int)
        samples = []
        for key in bins:
            entry = self.cells.get(tuple(key))
            samples.append(entry[:2] if entry and entry[2] >= cutoff else (np.nan, np.nan))
        values = np.array(samples).reshape(*xy.shape[:-1], 2)
        return values[..., 0], t - values[..., 1]
