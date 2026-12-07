"""Probe each saved library tile in the assembled MuJoCo and Newton scenes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.terrains.check_terrains import check_surfaces, reference_heights
from research_a.terrains.geometry import KINDS, CourseConfig
from research_a.terrains.library import GRID, ROOT, SPAWN, VERTICAL, VOID, patch_config


def verify(root, split):
    records = json.loads((root / "manifest.json").read_text())["patches"]
    assert len(records) == 420
    assert len({r["config"]["seed"] for r in records}) == len({r["sha256_geometry"] for r in records}) == 420
    records = [r for r in records if r["split"] == split]
    counts = Counter(r["config"]["kind"] for r in records)
    assert [counts[k] for k in KINDS] == {
        "train": [48] * 4 + [24] * 2,
        "validation": [10] * 6,
        "test": [20] * 6,
    }[split]
    positions, truth = [], []
    grid = np.load(root / split / "truth.npz")["height"]
    assert grid.shape == (len(records), 160, 160)
    fingerprint = set()
    max_quant_error = 0.0
    for r in records:
        cfg = CourseConfig(**r["config"])
        assert cfg.seed == patch_config(split, r["row"], r["col"]).seed
        tile = grid[r["truth_index"]]
        fingerprint.add(tile.tobytes())
        rng = np.random.default_rng(cfg.seed)
        index = rng.integers(0, 160, (32, 2))
        void = np.argwhere(tile == VOID)
        if cfg.kind in ("gaps", "stepping_stones"):
            assert len(void) > 0
            index[:8] = void[rng.integers(len(void), size=8)]
        xy = (index + 0.5) * GRID - SPAWN[:2]
        exact = reference_heights(cfg, xy)
        sample = tile[index[:, 0], index[:, 1]]
        assert np.array_equal(np.isnan(exact), sample == VOID)
        max_quant_error = max(max_quant_error, float(np.nanmax(abs(exact - sample * VERTICAL))))
        positions.append(xy + np.array(r["spawn_xyz"])[:2])
        truth.append(exact)
    assert max_quant_error <= VERTICAL / 2 + 1e-8
    assert len(fingerprint) == len(records)
    report, _ = check_surfaces(
        (root / split / "atlas.xml").read_text(), np.array(positions), np.array(truth), "cuda:0"
    )
    return dict(patches=len(records), counts=counts, truth_max_sample_error_m=max_quant_error, **report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "validation", "test"])
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    out = verify(args.root, args.split)
    (args.root / args.split / "checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)
