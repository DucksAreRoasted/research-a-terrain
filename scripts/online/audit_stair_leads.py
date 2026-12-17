"""Estimate which foot first settled on each ascending tread in the M7.23 demo."""

import argparse
import csv
import itertools
from pathlib import Path

import mujoco as mj
import numpy as np

from research_a.robots.g1 import FEET_NAMES


def leads(feet, treads, *, tolerance=0.025, dwell=4):
    """Require sustained near-surface, low drift. Ties and missed treads break pairs."""
    out = []
    for lo, hi, y, half, z in treads:
        x, lateral, h = feet.transpose(2, 0, 1)
        near = (
            (x >= lo) & (x < hi) & (abs(lateral - y) < half) & (abs(h - z) <= tolerance)
        )
        match = np.lib.stride_tricks.sliding_window_view(near, dwell, axis=0).all(-1)
        drift = np.linalg.norm(feet[dwell - 1 :] - feet[: len(match)], axis=-1)
        hits = [np.flatnonzero(mask) for mask in (match & (drift < 0.02)).T]
        times = [int(t[0]) if len(t) else len(feet) for t in hits]
        out.append(
            (
                "?" if abs(times[0] - times[1]) <= 1 else "LR"[np.argmin(times)],
                min(times),
            )
        )
    return out


def summarize(events):
    pairs = [
        (a, b)
        for (a, t), (b, u) in itertools.pairwise(events)
        if "?" not in (a, b) and t < u
    ]
    return {k: pairs.count(tuple(k)) for k in ("LL", "LR", "RL", "RR")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/btp/m720/demo"))
    parser.add_argument("--out", type=Path, default=Path("results/btp/stair_leads.csv"))
    args = parser.parse_args()
    model = mj.MjModel.from_binary_path(str(args.root / "course.mjb"))
    data = mj.MjData(model)
    z = np.load(args.root / "course.npz")["z"]
    sites = [model.site(n) for n in FEET_NAMES]
    ids = np.array([s.bodyid[0] for s in sites])
    local = np.stack([s.pos for s in sites])
    # In the paired capture tile 01 is the stair flight. Merge the flat summit.
    tiles = []
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.name.startswith("course_01_") and g.type[0] == mj.mjtGeom.mjGEOM_BOX:
            x, y, h = g.pos
            dx, dy, dz = g.size
            if h + dz > 0.01 and abs(y - 14) < 0.01:
                tiles.append((x - dx, x + dx, y, dy, h + dz))
    treads = []
    for a, b, y, w, h in sorted(tiles):
        if treads and h < treads[-1][-1] - 0.001:
            break
        if treads and abs(treads[-1][-1] - h) < 0.001:
            a = treads.pop()[0]
        treads.append((a, b, y, w, h))
    assert len(treads) == 6 and z.shape[1:] == (288, 46)
    rows = []
    for lane in range(1, 288, 6):
        seq = z[:, lane]
        q = seq[seq[:, 40] > 0, :36]
        feet = []
        for pose in q:
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            feet.append(
                data.xpos[ids]
                + np.einsum("bij,bj->bi", data.xmat[ids].reshape(2, 3, 3), local)
            )
        for dwell, tol in ((4, 0.025), (6, 0.02)):
            events = leads(np.asarray(feet), treads, tolerance=tol, dwell=dwell)
            rows.append(
                dict(
                    version="M7.11" if lane < 144 else "M7.23",
                    lane=lane % 144,
                    dwell=dwell,
                    sequence="".join(a for a, _ in events),
                    passed=int(seq[:, 42].max()),
                    **summarize(events),
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for dwell in (4, 6):
        for v in ("M7.11", "M7.23"):
            group = [r for r in rows if r["dwell"] == dwell and r["version"] == v]
            print(
                v,
                dwell,
                {
                    k: sum(r[k] for r in group)
                    for k in ("LL", "LR", "RL", "RR", "passed")
                },
            )


if __name__ == "__main__":
    main()
