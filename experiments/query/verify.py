"""Compare both raster sources with continuous geometry and reverse AD with central differences."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from research_a.perception.frames import heading
from research_a.replay.snapshots import OUT, output_dir
from research_a.terrain_query.query import GRID, Terrain
from research_a.terrains.geometry import KINDS, CourseConfig
from research_a.terrains.surface import Surface


def metrics(estimate, exact):
    solid = np.isfinite(exact)
    paired = solid & np.isfinite(estimate)
    err = abs(estimate[paired] - exact[paired]) * 100
    return {
        "n": int(exact.size),
        "solid": int(solid.sum()),
        "paired": len(err),
        "coverage_pct": 100 * len(err) / int(solid.sum()) if solid.any() else None,
        "mae_cm": float(err.mean()) if err.size else None,
        "p95_cm": float(np.percentile(err, 95)) if err.size else None,
        "over5": int((err > 5).sum()),
        "void": int((~solid).sum()),
        "false_height": int((~solid & np.isfinite(estimate)).sum()),
    }


def verify(kind, out=OUT):
    data = dict(np.load(out / f"{kind}.npz"))
    surface = Surface(CourseConfig(**json.loads(str(data["course"]))))
    rng = np.random.default_rng(108)
    groups = ("pelvis", "feet", "patch", "free")
    names = ("truth", "observed")
    values = {name: [] for name in names}
    errors = {name: [] for name in names}
    world, heights = [], []
    eps = 0.001
    for i, pose in enumerate(data["truth_pose"]):
        basis = heading(pose)[1]
        obs = Terrain.from_replay(data, i)
        truth = Terrain.from_surface(surface, pose, basis)
        free = GRID[
            rng.integers(15, 108, 256), rng.integers(10, 70, 256)
        ] + rng.uniform(0.003, 0.017, (256, 2))
        qs = [
            obs.query_pelvis(),
            obs.query_feet(data["feet"][i], data["yaw"][i]),
            obs.query_patch([[0.35, 0.12], [0.55, -0.12]]),
            obs.query(free),
        ]
        points = np.concatenate([q.xy.reshape(-1, 2) for q in qs])
        world.append(points @ basis + pose[:2])
        heights.append(pose[2])
        for name, m in zip(names, (truth, obs)):
            values[name].append(
                m.query(points).height
                if name == "truth"
                else np.concatenate([q.height.ravel() for q in qs])
            )
            g = m.gradient(free)
            keep = np.isfinite(g).all(1)
            np.testing.assert_array_equal(keep, m.query(free).interior)
            q = free[keep].astype("f")
            plus, minus = (
                q[:, None, :] + np.eye(2, dtype="f") * eps,
                q[:, None, :] - np.eye(2, dtype="f") * eps,
            )
            zp, zm = m.query(np.stack([plus, minus])).height
            fd = (zp - zm) / np.diagonal(plus - minus, axis1=1, axis2=2)
            errors[name].append(np.column_stack([g[keep], abs(fd - g[keep])]))
    world = np.stack(world)
    exact = surface.sample(world) - np.array(heights)[:, None]
    obstacle = surface.zone(world)
    report = {"frames": len(world), "step_range": data["step"][[0, -1]].tolist()}
    for name in names:
        z = np.stack(values[name])
        stats = {
            "all": metrics(z, exact),
            "obstacle": metrics(z[obstacle], exact[obstacle]),
        }
        start = 0
        for label, q in zip(groups, qs):
            s = slice(start, start + q.height.size)
            stats[label] = metrics(z[:, s], exact[:, s])
            zone = obstacle[:, s]
            stats[label + "_obstacle"] = metrics(z[:, s][zone], exact[:, s][zone])
            start = s.stop
        test = np.concatenate(errors[name])
        err = test[:, 2:]
        stats["grad"] = {
            "attempted": len(world) * len(free),
            "tested": len(test),
            "nonflat": int((np.linalg.norm(test[:, :2], axis=1) > 1e-4).sum()),
            "max_abs": float(err.max()),
            "p99_abs": float(np.percentile(err, 99)),
            "failed": int((err.max(1) > 3e-4).sum()),
        }
        report[name] = stats
    print(kind, report["observed"]["all"], report["observed"]["grad"], flush=True)
    return report


if __name__ == "__main__":
    out = output_dir()
    with ProcessPoolExecutor(6) as pool:
        reports = dict(zip(KINDS, pool.map(verify, KINDS, [out] * len(KINDS))))
    (out / "metrics.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
    assert not any(
        row[k]["grad"]["failed"]
        for row in reports.values()
        for k in ("truth", "observed")
    )
