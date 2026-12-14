"""Generate a separate new-seed validation batch without touching the test library."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research_a.online.dynamics import new_model
from research_a.online.terrain_course import TerrainCourse, stage_specs
from scripts.online.tri_analyze import save
from scripts.online.tri_branches import TICKS, branch
from scripts.online.tri_candidates import extract
from scripts.online.tri_factor import SHA, course_environment, load, run

OFFSET = 16000


def make_env(cp, row, count, seed, imagine=False, *, offset=OFFSET):
    specs = [
        (name + "_veto", replace(cfg, seed=cfg.seed + offset))
        for name, cfg in stage_specs("D", "validation", [row], box_layout="v2")
    ]
    atlas = TerrainCourse(specs, pit_floor=cp["config"]["pit_floor"])
    return course_environment(cp, atlas, count, seed, imagine)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[4, 7, 9])
    p.add_argument("--offset", type=int, default=OFFSET)
    p.add_argument("--seed", type=int, default=333)
    args = p.parse_args()
    factory = partial(make_env, offset=args.offset)
    args.repeats = 4
    args.baseline_only = True
    args.out = args.root / "factor"
    args.out.mkdir(parents=True, exist_ok=False)
    dest = args.root / "branches"
    dest.mkdir()
    torch.manual_seed(args.seed)
    cp, actor = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    (args.root / "veto_protocol.json").write_text(
        json.dumps({**vars(args), "sha256": SHA}, default=str, indent=2)
    )
    frames = []
    for row in args.rows:
        run(cp, actor, row, args, make_env=factory)
        with np.load(args.out / f"row{row}.npz") as f:
            source = dict(f)
        records, z = branch(
            cp, actor, wm, row, args.seed, source, TICKS, make_env=factory
        )
        save(dest / f"row{row}.csv", records)
        np.savez_compressed(dest / f"row{row}_150.npz", **z)
        frames.append(extract(cp, wm, args.root, row, args.seed, make_env=factory))
        print("checked", row, len(records), flush=True)
    pd.concat(frames, ignore_index=True).to_csv(
        args.root / "fresh.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
