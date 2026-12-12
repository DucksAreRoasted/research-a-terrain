"""Audit saved FastD poses. Frame differences estimate speed, never contact force."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from research_a.online.env import flat_model
from research_a.online.hiking_edges import (
    EdgeIndex,
    exposed_rims,
    foot_volume,
    world_points,
)
from research_a.online.terrain_course import CourseGeometry, TerrainCourse
from research_a.online.transfer_holdout import blind_specs


def state(qpos, device):
    rotation = Rotation.from_quat(qpos[:, 3:7], scalar_first=True).as_matrix()
    return tuple(
        torch.as_tensor(x, device=device, dtype=torch.float32)
        for x in (qpos[:, :3], rotation, qpos[:, 7:])
    )


class Audit:
    def __init__(self, name, cfg, model, device):
        self.device = device
        self.atlas = TerrainCourse([(name, cfg)])
        self.lines = exposed_rims(self.atlas.tiles[0][0])
        self.index = EdgeIndex(self.lines, device)
        self.geo = CourseGeometry(model, device, self.atlas.lookup(device))
        self.local = torch.as_tensor(
            foot_volume(model), device=device, dtype=torch.float32
        )

    @torch.no_grad()
    def trace(self, q):
        s = state(q, self.device)
        pts = world_points(self.geo, s, self.local)
        previous = torch.cat((pts[:1], pts[:-1]))
        reward, depth = self.index.reward(previous, pts)
        sole = self.geo.points(s)
        h, valid = self.geo.terrain.walkable(sole[..., :2])
        near = valid & ((sole[..., 2] - h).abs() <= 0.035)
        return {
            k: v.cpu().numpy()
            for k, v in dict(
                points=pts, depth=depth, reward=reward, near=near, sole=sole
            ).items()
        }


def overview(specs, audits, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for ax, (key, cfg) in zip(axes.flat, specs.items()):
        a = audits[key]
        faces = sorted(
            (p.top for p in a.atlas.tiles[0][0]), key=lambda f: f[:, 2].mean()
        )
        ax.add_collection(
            PolyCollection(
                [f[:, :2] for f in faces],
                array=np.array([f[:, 2].mean() for f in faces]),
                cmap="Blues",
                edgecolors="none",
            )
        )
        ax.add_collection(
            LineCollection(a.lines[:, :, :2], colors="#e65b2c", linewidths=1.1)
        )
        ax.set(
            xlim=(-0.1, 8.1),
            ylim=(-0.1, 8.1),
            aspect="equal",
            title=cfg.kind.replace("_", " ").title(),
        )
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([0, 2, 4, 6, 8])
    fig.suptitle(
        "Exposed rims in orange   /   terrain height in blue   /   metres", fontsize=15
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("results/transfer/video/blind"))
    p.add_argument("--output", type=Path, default=Path("results/hiking"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    meta = json.loads((args.folder / "FastD.json").read_text())
    specs = dict(blind_specs())
    model = flat_model()
    audits = {k: Audit(k, c, model, args.device) for k, c in specs.items()}
    overview(specs, audits, args.output / "rims.png")
    rows = []
    hashes = {}
    for seed in sorted({r["seed"] for r in meta["rows"]}):
        path = args.folder / f"FastD.{seed}.npz"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        poses = np.load(path)["qpos"]
        for i, r in enumerate(r for r in meta["rows"] if r["seed"] == seed):
            q = poses[: int(r["steps"]) + 1, i]
            trace = audits[r["tile"]].trace(q)
            d = trace["depth"].max(-1)
            coverage = trace["near"].mean(-1)
            valid = (q[:, 0] > 1.85)[:, None] & (coverage > 0)
            hit = (d > 0) & valid
            # These are foot-frames, not independent landings or measured loads.
            low = valid & (coverage < 0.75)
            peak = int(np.argmin(np.where(hit.any(1), trace["reward"], 0)))
            rows.append(
                dict(
                    seed=seed,
                    index=i,
                    tile=r["tile"],
                    kind=r["kind"],
                    passed=bool(r["passed"]),
                    frames=len(q) - 1,
                    near_surface=int(valid.sum()),
                    low=int(low.sum()),
                    inside=int(hit.sum()),
                    low_inside=int((low & hit).sum()),
                    peak_frame=peak,
                    peak_reward=float(trace["reward"][peak]),
                    max_depth_m=float(d.max()),
                )
            )
    output = dict(
        checkpoint_sha256=meta["sha256"],
        pose_sha256=hashes,
        definition="Foot-frames after base x > 1.85 m with at least one of 15 sole probes within 35 mm of a walkable surface. Low <75% coverage. Inside if any volume point penetrates a virtual rim. Finite differences at 50 Hz. No force labels.",
        rims={k: len(a.lines) for k, a in audits.items()},
        rows=rows,
    )
    (args.output / "geometry.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    for kind in sorted({r["kind"] for r in rows}):
        group = [r for r in rows if r["kind"] == kind]
        print(
            kind,
            {
                k: sum(r[k] for r in group)
                for k in ("near_surface", "low", "inside", "low_inside")
            },
            min(group, key=lambda r: r["peak_reward"])["index"],
        )


if __name__ == "__main__":
    main()
