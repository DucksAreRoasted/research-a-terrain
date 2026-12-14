"""Count changed D8500 terrain raster nodes within each edited tile."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research_a.online.wm_terrain import RESOLUTION, G1Terrain, versions
from scripts.online.tri_factor import load
from scripts.online.tri_neighborhood import parameters, scene


def maps(split):
    for cm in [0, -2, 2, -1, 1]:
        edit = (cm / 100, 0, 0, 0)
        atlas = scene(split, edit)
        h = G1Terrain.from_course(atlas, "cuda:0").h.cpu().numpy()
        if not cm:
            center = h
        for i, (x, y, _) in enumerate(atlas.origins):
            a, b = np.rint(np.array([x, y]) / RESOLUTION).astype(int)
            size = round(8 / RESOLUTION) + 1
            s = np.s_[a : a + size, b : b + size]
            diff = abs(h[s] - center[s])
            yield {
                "split": split,
                "cm": cm,
                "tile": i,
                "front": parameters(split, edit)[i][0],
                "nodes": int((diff > 1e-5).sum()),
                "max_diff": diff.max(),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cp, _ = load(args.checkpoint)
    print(versions(cp["config"]))
    assert versions(cp["config"]) == ("g1", "g1")
    pd.DataFrame(row for split in ["dev", "test"] for row in maps(split)).to_csv(
        args.out, index=False
    )
