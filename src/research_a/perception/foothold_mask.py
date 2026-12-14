"""Causal clearance from unknown cells and height discontinuities in a terrain memory."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def clearance(memory, xy, t, control_step, max_radius, jump_m=0.04):
    """Clearance in metres at the queried world bins; 0 forbids an unknown/edge cell.

    Unknown cells include expired observations. Rasterize with a halo so a foot-window
    boundary alone does not introduce an edge. Both cells of a 4-neighbor jump are seeds.
    """
    cell = memory.cell_size
    keys = np.floor(xy / cell).astype(int)
    halo = int(np.ceil(max_radius / cell)) + 2
    lo = keys.reshape(-1, 2).min(axis=0) - halo
    hi = keys.reshape(-1, 2).max(axis=0) + halo + 1
    grid = np.full(hi - lo, np.nan)
    cutoff, _ = memory.cutoff(t, control_step)
    for (x, y), (h, _, stamp) in memory.cells.items():
        if stamp >= cutoff and lo[0] <= x < hi[0] and lo[1] <= y < hi[1]:
            grid[x - lo[0], y - lo[1]] = h
    unsafe = ~np.isfinite(grid)
    dx = abs(np.diff(grid, axis=0)) > jump_m
    dy = abs(np.diff(grid, axis=1)) > jump_m
    unsafe[:-1] |= dx
    unsafe[1:] |= dx
    unsafe[:, :-1] |= dy
    unsafe[:, 1:] |= dy
    index = keys - lo
    distances = distance_transform_edt(~unsafe) * cell if unsafe.any() else np.full(grid.shape, np.inf)
    return distances[index[..., 0], index[..., 1]]
