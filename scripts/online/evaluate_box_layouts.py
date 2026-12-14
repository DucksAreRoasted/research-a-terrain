"""Paired MuJoCo diagnostic on previously inspected random-box holdout seeds."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from evaluate_pstm_holdout import evaluate
from research_a.online.env import flat_model
from research_a.online.terrain_course import TerrainCourse
from research_a.online.transfer_holdout import blind_specs, geometry_id, SEEDS


def layouts(version):
    return [(name, replace(cfg, profile="random_boxes_v2") if version == "v2" else cfg)
            for name, cfg in blind_specs() if cfg.kind == "random_boxes"]


def contacts(name, cfg, poses):
    atlas = TerrainCourse([(name, cfg)])
    parts = atlas.tiles[0][0]
    model = flat_model(terrain=atlas, ground_plane=False)
    data = mj.MjData(model)
    feet = {i for i in range(model.ngeom) if "_foot" in model.geom(i).name}
    boxes = {model.geom(f"course_00_{i:04}").id: p.top[0, 2]
             for i, p in enumerate(parts) if p.top[0, 2] > 0}
    assert feet and boxes
    touched, tops = set(), set()
    for q in poses:
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        for contact in data.contact:
            g, foot = contact.geom
            if g in feet:
                g, foot = foot, g
            if g in boxes and foot in feet:
                touched.add(g)
                if abs(contact.frame[2]) > .9 and abs(contact.pos[2]-boxes[g]) < .015:
                    tops.add(g)
    return dict(touched=len(touched), tops=len(tops), boxes=len(boxes),
                centre=sum(bool(p.top[:, 1].min() <= 4 <= p.top[:, 1].max())
                           for p in parts if p.top[0, 2] > 0),
                final_x=float(poses[-1, 0]), geometry=geometry_id(cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    report = dict(sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  round=cp["round"], pose_hz=50, max_steps=1050, rows=[])
    for seed in SEEDS:
        for version in ("v1", "v2"):
            specs = layouts(version)
            path = args.output / f"{version}-{seed}.npz"
            torch.manual_seed(seed)
            rows = evaluate(cp, [], 2, seed, 1050, specs=specs, trajectory=path)
            poses = np.load(path)["qpos"]
            if version == "v1":
                starts = poses[0].copy()
            else:
                np.testing.assert_allclose(poses[0], starts, atol=1e-6)
            for i, row in enumerate(rows):
                cfg = dict(specs)[row["tile"]]
                row.update(version=version, terrain_seed=cfg.seed,
                           **contacts(row["tile"], cfg, poses[:int(row["steps"])+1, i]))
            report["rows"].extend(rows)
            (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            print(seed, version, sum(r["passed"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
