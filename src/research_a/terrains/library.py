"""Reproducible 8 m G1 terrain curriculum, independent splits and metric truth grids."""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from research_a.paths import RESULTS
from research_a.terrains.geometry import (
    KINDS,
    CourseConfig,
    Patch,
    append_patches,
    numbers,
    slab,
)

SIZE = (8.0, 8.0)
SPAWN = np.array([0.30, 4.0, 0.0])
LEVELS = 12
TRAIN_COLUMNS = tuple(
    kind for kind, count in zip(KINDS, (4, 4, 4, 4, 2, 2), strict=True) for _ in range(count)
)
GRID = 0.05
VERTICAL = 0.005
VOID = -32768
ROOT = RESULTS / "terrain_library"


def patch_config(split, row, col):
    columns = TRAIN_COLUMNS if split == "train" else KINDS
    rows = {"train": 12, "validation": 10, "test": 20}[split]
    if not (0 <= row < rows and 0 <= col < len(columns)):
        raise ValueError("Patch index outside split")
    level = round(row * (LEVELS - 1) / (rows - 1))
    base = {"train": 100000, "validation": 200000, "test": 300000}[split]
    return CourseConfig(
        columns[col], level / (LEVELS - 1), base + row * len(columns) + col, SIZE, "library_v1"
    )


@lru_cache(maxsize=64)
def config_from_id(terrain_id):
    match = re.fullmatch(r"(train|validation|test)_r(\d{2})_c(\d{2})", terrain_id)
    if not match:
        raise ValueError(f"Invalid library ID {terrain_id}")
    split, row, col = match.groups()
    return patch_config(split, int(row), int(col))


def stagger_boxes(boxes, start, end, rng):
    """Keep each solid, blocking three centre crossings and nearby straight lines."""
    if len(boxes) < 7:
        raise ValueError("Staggered layout needs at least seven boxes")
    # Minimum half-width is 0.19 m. Lateral projections overlap even with jitter,
    # but the anchors are separated in x so the robot can still weave around them.
    sides = rng.permutation([-.56, -.28, .28, .56])
    offsets = [0., *sides[:2], 0., *sides[2:], 0.]
    pitch = (end - start) / len(offsets)
    placed = []
    for i, index in enumerate(rng.permutation(len(boxes))):
        top = boxes[index].top
        hx, hy = np.ptp(top[:, :2], axis=0) / 2
        for _ in range(2048):
            if i < len(offsets):
                x = start + pitch * (i + rng.uniform(.36, .64))
                y = SPAWN[1] + offsets[i] + rng.uniform(-.035, .035)
            else:
                x = rng.uniform(start + hx, end - hx)
                y = rng.uniform(hy, SIZE[1] - hy)
            if all(abs(x-u) >= hx+w+.025 or abs(y-v) >= hy+h+.025
                   for u, v, w, h in placed):
                placed.append((x, y, hx, hy))
                top[:, :2] += np.array([x, y]) - top[:, :2].mean(axis=0)
                break
        else:
            raise ValueError("Could not place non-overlapping random boxes")


def generate_patch(cfg):
    if tuple(cfg.size) != SIZE:
        raise ValueError("The library_v1 patch is 8 by 8 metres")
    rng = np.random.default_rng(cfg.seed)
    d = cfg.difficulty
    start, end = rng.uniform(1.85, 2.0), rng.uniform(7.05, 7.35)
    width = SIZE[1]
    parts = [slab(0, start, 0, width), slab(end, 8, 0, width)]
    if cfg.kind == "random_rough":
        x = np.linspace(start, end, 1 + int(np.ceil((end - start) / 0.48)))
        y = np.linspace(0, width, 18)
        z = rng.uniform(-1, 1, (len(x), len(y))) * (0.02 + 0.08 * d)
        z[[0, -1]] = 0
        nodes = np.dstack((*np.meshgrid(x, y, indexing="ij"), z))
        for i in range(len(x) - 1):
            for j in range(len(y) - 1):
                a, b, c, e = nodes[i, j], nodes[i + 1, j], nodes[i + 1, j + 1], nodes[i, j + 1]
                parts.extend([Patch(np.array([a, b, c])), Patch(np.array([a, c, e]))])
    elif cfg.kind == "stairs":
        n = rng.integers(5, 8)
        widths = rng.uniform(0.86, 1.14, 2 * n)
        edges = start + np.r_[0.0, np.cumsum(widths)] / widths.sum() * (end - start)
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            parts.append(slab(a, b, 0, width, min(i + 1, 2 * n - i) * (0.05 + 0.13 * d)))
    elif cfg.kind == "gaps":
        n = rng.integers(3, 6)
        edges = np.linspace(start, end, n + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            center = a + (b - a) * rng.uniform(0.4, 0.6)
            half = (0.05 + 0.25 * d) / 2
            parts.extend([slab(a, center - half, 0, width), slab(center + half, b, 0, width)])
    elif cfg.kind == "stepping_stones":
        # Variable row/column pitches with exact clear gaps between neighboring stones.
        nx, ny = 10, 15
        gap = 0.05 + 0.20 * d

        def bounds(a, b, n):
            weights = rng.uniform(0.88, 1.12, n)
            return a + (b - a) * np.r_[0.0, np.cumsum(weights)] / weights.sum()

        x, y = bounds(start, end, nx), bounds(0, width, ny)
        for a, b in zip(x[:-1], x[1:]):
            for c, e in zip(y[:-1], y[1:]):
                parts.append(
                    slab(a + gap / 2, b - gap / 2, c + gap / 2, e - gap / 2, rng.uniform(-0.025, 0.05) * d)
                )
    elif cfg.kind == "random_boxes":
        parts.append(slab(start, end, 0, width))
        if cfg.profile == "m5_chicane":
            # Cross a raised block or shift into a clear 0.64 m opening.
            side = rng.choice([-1, 1])
            for i, x in enumerate(np.linspace(start + .5, end - .5, 4)):
                center = 4 + side * (-1)**i * rng.uniform(.34, .44)
                height = .035 + .11 * d
                for lo, hi in [(1.8, center - .32), (center + .32, 6.2)]:
                    parts.append(slab(x - .16, x + .16, lo, hi, height))
            return parts, SPAWN.copy()
        for a in np.linspace(start, end, 9)[:-1]:
            for y in np.arange(0.5, width, 1.0):
                if rng.random() < 0.32:
                    continue
                pitch = (end - start) / 8
                x = a + pitch * rng.uniform(0.40, 0.60)
                cy = y + rng.uniform(-0.1, 0.1)
                hx, hy = pitch * rng.uniform(0.19, 0.35), rng.uniform(0.19, 0.34)
                parts.append(slab(x - hx, x + hx, cy - hy, cy + hy, 0.03 + 0.15 * d * rng.uniform(0.35, 1)))
        if cfg.profile == "random_boxes_v2":
            stagger_boxes(parts[3:], start, end, rng)
    else:
        mid = rng.uniform(0.4, 0.6) * (end - start) + start
        for a, b in [(start, mid), (mid, end)]:
            crest = (a + b) / 2
            height = (crest - a) * np.tan(np.deg2rad(5 + 15 * d))
            parts.extend([slab(a, crest, 0, width, 0, height), slab(crest, b, 0, width, height, 0)])
    return parts, SPAWN.copy()


def truth_grid(parts):
    """Cell-center top surface in [x,y] order, rounded to 5 mm. Void has its own code."""
    axis = (np.arange(160) + 0.5) * GRID
    heights = np.full((160, 160), -np.inf)
    for part in parts:
        v = part.top
        lo = np.searchsorted(axis, v[:, :2].min(axis=0) - 1e-10)
        hi = np.searchsorted(axis, v[:, :2].max(axis=0) + 1e-10)
        i, j = slice(lo[0], hi[0]), slice(lo[1], hi[1])
        x, y = axis[i, None], axis[None, j]
        edges = np.roll(v, -1, axis=0) - v
        inside = np.ones((len(x), y.shape[1]), bool)
        for point, edge in zip(v, edges):
            inside &= edge[0] * (y - point[1]) - edge[1] * (x - point[0]) >= -1e-10
        n = np.cross(edges[0], edges[1])
        plane = v[0, 2] - (n[0] * (x - v[0, 0]) + n[1] * (y - v[0, 1])) / n[2]
        heights[i, j] = np.maximum(heights[i, j], np.where(inside, plane, -np.inf))
    return np.where(np.isfinite(heights), np.rint(heights / VERTICAL), VOID).astype(np.int16)


def new_scene(name):
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "asset")
    ET.SubElement(root, "worldbody")
    return root


def export(output):
    records, hashes = [], set()
    for split, rows, cols in (("train", 12, 20), ("validation", 10, 6), ("test", 20, 6)):
        directory = output / split
        directory.mkdir(parents=True, exist_ok=True)
        atlas = new_scene(split)
        grids = []
        for row in range(rows):
            for col in range(cols):
                cfg = patch_config(split, row, col)
                parts, spawn = generate_patch(cfg)
                patch_id = f"{split}_r{row:02}_c{col:02}"
                geom = b"".join(p.top.astype("<f8").tobytes() for p in parts)
                signature = hashlib.sha256(geom).hexdigest()
                if signature in hashes:
                    raise ValueError(f"Duplicate geometry for {patch_id}")
                hashes.add(signature)
                tile = new_scene(patch_id)
                append_patches(tile, parts, spawn, "terrain")
                ET.ElementTree(tile).write(directory / f"{patch_id}.xml", encoding="utf-8")
                offset = np.array([8.0 * row, 8.0 * col, 0.0])
                # Store names and transforms in one self-contained MJCF for either backend.
                for asset in tile.find("asset"):
                    asset.set("name", patch_id + "_" + asset.get("name"))
                    atlas.find("asset").append(asset)
                for g in tile.find("worldbody"):
                    g.set("pos", numbers(np.fromstring(g.get("pos"), sep=" ") + offset))
                    g.set("name", "terrain_" + patch_id + "_" + g.get("name"))
                    if g.get("mesh"):
                        g.set("mesh", patch_id + "_" + g.get("mesh"))
                    atlas.find("worldbody").append(g)
                ET.SubElement(
                    atlas.find("worldbody"),
                    "site",
                    name=patch_id,
                    pos=numbers(offset),
                    size=".01",
                    group="4",
                    rgba="0 0 0 0",
                )
                records.append(
                    dict(
                        id=patch_id,
                        split=split,
                        row=row,
                        col=col,
                        level=round(cfg.difficulty * 11),
                        config=asdict(cfg),
                        spawn_xyz=offset.tolist(),
                        sha256_geometry=signature,
                        file=f"{split}/{patch_id}.xml",
                        truth_index=len(grids),
                    )
                )
                grids.append(truth_grid(parts))
        ET.ElementTree(atlas).write(directory / "atlas.xml", encoding="utf-8")
        np.savez_compressed(
            directory / "truth.npz",
            height=np.stack(grids),
            resolution_m=GRID,
            height_unit_m=VERTICAL,
            void_code=VOID,
            tile_origin_from_spawn=-SPAWN,
        )
        print(split, len(grids), flush=True)
    (output / "manifest.json").write_text(json.dumps(dict(version=1, patches=records), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    export(p.parse_args().output)
