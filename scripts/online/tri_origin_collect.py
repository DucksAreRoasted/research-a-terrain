"""Shift only the 4 cm sampling lattice. Geometry, rewards and joint trajectories stay fixed."""

import argparse
from itertools import product
from pathlib import Path

import torch

from research_a.online.dynamics import new_model
from research_a.online.wm_terrain import RESOLUTION, G1Terrain, versions
from scripts.online.tri_factor import load
from scripts.online.tri_resolution_collect import Mixed, collect


def shifted(fine, x, y):
    if fine.scale != 4 or x not in range(4) or y not in range(4):
        raise ValueError("Expected 1 cm source with offsets 0 to 3 cm")
    return G1Terrain(
        fine.h[x::4, y::4].contiguous(), origin=(x * RESOLUTION / 4, y * RESOLUTION / 4)
    )


def variants(coarse, fine):
    arms = {"base": coarse}
    for x, y in product(range(4), repeat=2):
        grid = shifted(fine, x, y)
        if x == y == 0:
            torch.testing.assert_close(grid.h, coarse.h, atol=0, rtol=0)
            continue
        arms[f"p{x}{y}"] = grid
        if x % 2 == 0 and y % 2 == 0:
            arms[f"feat{x}{y}"] = Mixed(grid, coarse)
            arms[f"gap{x}{y}"] = Mixed(coarse, grid)
    return arms


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "source", "ref", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cp, _ = load(args.path)
    assert versions(cp["config"]) == ("g1", "g1")
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for split in ["dev", "test"]:
        collect(cp, wm, args.source, args.ref, args.out, split, variants=variants)
