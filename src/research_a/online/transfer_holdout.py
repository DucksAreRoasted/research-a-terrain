"""Preassigned blind geometries. Hash actual solids independently of labels."""

from dataclasses import replace
import hashlib

import numpy as np

from research_a.online.terrain_course import course_specs, stage_patch

ROWS = (1, 3, 5, 7, 9)
SEEDS = (731041, 731042)


def blind_specs():
    for i, (name, cfg) in enumerate(course_specs("validation", ROWS)):
        yield "blind_" + name, replace(cfg, seed=731100+i)


def geometry_id(cfg):
    parts, _ = stage_patch(cfg)
    digest = hashlib.sha256()
    for part in parts:
        digest.update(np.asarray(part.top, dtype="<f8").tobytes())
        digest.update(np.asarray([part.bottom, part.box], dtype="<f8").tobytes())
    return digest.hexdigest()


def manifest():
    known = {geometry_id(cfg) for split, n, variants in
             (("train", 12, 2), ("validation", 10, 1), ("test", 20, 1))
             for _, cfg in course_specs(split, range(n), variants)}
    tiles = [dict(tile=name, seed=cfg.seed, geometry=geometry_id(cfg))
             for name, cfg in blind_specs()]
    hashes = {t["geometry"] for t in tiles}
    if len(hashes) != len(tiles) or hashes & known:
        raise ValueError("Blind geometry overlaps a known tile")
    return dict(seeds=SEEDS, repeats=2, steps=1050, tiles=tiles)
