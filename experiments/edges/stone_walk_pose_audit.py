"""Pair pelvic-grid void reports from two reconstructions of the same G1 walk."""
import csv
import json

import mujoco
import numpy as np

from research_a.paths import RESULTS
from research_a.perception.frames import heading
from research_a.perception.observations import PELVIS_GRID
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.simulation.sensors import MOUNT, camera_rays
from research_a.terrains.generator import terrain_xml
from research_a.terrains.geometry import CourseConfig
from research_a.terrains.surface import Surface

SOURCE = RESULTS / "sparse_grids/walk"
OUT = RESULTS / "stone_walk_pose_audit"
RAYS = camera_rays()


def grid_xy(grid, pose):
    return grid @ heading(pose)[1] + pose[:2]


def reconstruct(poses, depth, times, steps, history, fine_frame=None, fine_grid=None):
    mapper = ShortTerrainMap(history)
    heights, ages, origins = [], [], []
    for j, (pose, im, t, step) in enumerate(zip(poses, depth, times, steps, strict=True)):
        rot, basis = heading(pose)
        local = organized_points(RAYS, im, MOUNT)
        layers = mapper.sample_layers(local, pose, rot, basis, PELVIS_GRID @ basis + pose[:2], t, step)
        heights.append(layers.height)
        ages.append(layers.age_steps)
        origins.append(pose[2] + mapper.z_offset)
        if j == fine_frame:
            return mapper.query_layers(fine_grid @ basis + pose[:2]).height
    return np.array(heights), np.array(ages), np.array(origins)


def surface_distance(xy, surface):
    # All surfaces in this patch are axis-aligned boxes (including start and end).
    dist = np.full(xy.shape[:-1], np.inf)
    for part in surface.parts:
        assert part.box
        p = part.top[:, :2] - surface.spawn[:2]
        delta = np.maximum(np.maximum(p.min(axis=0) - xy, xy - p.max(axis=0)), 0)
        dist = np.minimum(dist, np.linalg.norm(delta, axis=-1))
    return dist


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    raw_path, = SOURCE.glob("g1_walk_*_c??.npz")
    with np.load(raw_path) as raw, np.load(raw_path.with_name(raw_path.stem + "_mujoco_maps.npz")) as old:
        ids = raw["camera_index"]
        depth = raw["ranges"]
        tp, ep = raw["truth_pose"][ids], old["estimated_pose"]
        t, steps, history = old["t"], old["control_step"], int(old["max_age_steps"])
        cfg = CourseConfig(**json.loads(str(raw["course_json"])))
        np.testing.assert_array_equal(raw["t"][ids], t)
        np.testing.assert_array_equal(raw["control_step"][ids], steps)
        np.testing.assert_array_equal(old["truth_pose"], tp)
        assert depth.shape == (len(t), 80, 128)
        est, est_age, origin = reconstruct(ep, depth, t, steps, history)
        np.testing.assert_array_equal((est - origin[:, None, None]).astype("f"), old["dense_pelvis_grid_height"])
        np.testing.assert_array_equal(est_age, old["dense_pelvis_grid_age_steps"])
    exact, exact_age, _ = reconstruct(tp, depth, t, steps, history)
    surface = Surface(cfg)
    xy = np.stack([grid_xy(PELVIS_GRID, p) for p in tp])
    truth = surface.sample(xy)
    with np.load(SOURCE / "surface_truth.npz") as ref:
        np.testing.assert_array_equal(ref["t"], t)
        np.testing.assert_array_equal(truth.astype("f"), ref["pelvis_grid"])
    model = mujoco.MjModel.from_xml_string(terrain_xml(cfg))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for pos, h in zip(xy.reshape(-1, 2), truth.flat, strict=True):
        d = mujoco.mj_ray(model, data, np.r_[pos, 5.], np.array([0., 0., -1.]), None, True, -1, np.empty(1, np.int32))
        np.testing.assert_allclose(5.-d if d >= 0 else np.nan, h, atol=1e-5)
    void = surface.zone(xy) & ~np.isfinite(truth)
    e, g = void & np.isfinite(est), void & np.isfinite(exact)
    both, drift, opposite = e & g, e & ~g, g & ~e
    assert int(e.sum()) == 145 and int(void.sum()) == 1292
    distance = 100 * surface_distance(xy, surface)
    report = dict(frames=len(t), history_steps=history, void_queries=int(void.sum()),
                  estimated_pose=int(e.sum()), true_pose=int(g.sum()), both=int(both.sum()),
                  estimated_pose_only=int(drift.sum()), true_pose_only=int(opposite.sum()),
                  neither=int((void & ~e & ~g).sum()))
    report["edge_distance_cm"] = {}
    for name, mask in [("both", both), ("estimated_pose_only", drift), ("true_pose_only", opposite)]:
        v = distance[mask]
        if len(v):
            report["edge_distance_cm"][name] = dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                                                    within_2cm=int((v <= 2).sum()))
    with (OUT / "paired_voids.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_0based", "time_s", "step", "x_forward_cm", "y_left_cm", "estimated_z_m",
                         "true_pose_z_m", "estimated_age_steps", "true_pose_age_steps", "edge_distance_cm", "group"])
        for j, a, b in np.argwhere(e | g):
            group = "both" if both[j,a,b] else "estimated_pose_only" if e[j,a,b] else "true_pose_only"
            writer.writerow([j, round(t[j], 6), steps[j], *(PELVIS_GRID[a,b]*100).round().astype(int),
                             est[j,a,b], exact[j,a,b], est_age[j,a,b], exact_age[j,a,b], distance[j,a,b], group])
    np.savez_compressed(OUT / "paired.npz", t=t, steps=steps, estimated_z=est, true_pose_z=exact,
                        truth_z=truth, void=void, xy_true=xy, age_est=est_age, age_true=exact_age,
                        edge_distance_cm=distance)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
