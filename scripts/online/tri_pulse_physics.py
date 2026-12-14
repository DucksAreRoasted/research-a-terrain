"""Apply the exact first P12 joint targets before releasing control to D8500 in Warp."""

import argparse
from pathlib import Path

import numpy as np

from scripts.online.tri_factor import load
from scripts.online.tri_feedback_physics import replay
from scripts.online.tri_pulse_collect import CASES

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("path", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    p.add_argument("--primary-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cp, actor = load(args.path)
    assert actor.single_frame and actor.linear_actions
    for milli, seed in CASES[:1] if args.primary_only else CASES:
        for level in args.rows:
            name = f"{level}_{milli}_{seed}_normal.npz"
            with np.load(args.root / "p12" / name) as f:
                first = f["target"][0]
            data = replay(cp, actor, args.root, args.out, level, first=first)
            np.savez(args.out / name, **data)
            print(
                name,
                abs(first - data["target"][0]).max(),
                data["failed"].sum(),
                flush=True,
            )
