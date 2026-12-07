"""Paired accuracy of the 3 m frontal map, using archived rays and true query locations."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mapping.walking_audit import score
from research_a.paths import RESULTS
from research_a.perception.frames import heading
from research_a.perception.memory import TerrainMemory
from research_a.perception.observations import TerrainWindows
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.simulation.sensors import MOUNT, camera_rays, yaw_rotation
from research_a.terrains.geometry import KINDS, CourseConfig
from research_a.terrains.library import patch_config
from research_a.terrains.surface import Surface

OUT = RESULTS / "short_map_accuracy"


def uncertainty_counts(height, uncertainty, truth, zone):
    """Threshold evaluation only on supported, mapped terrain in the obstacle zone."""
    paired = zone & np.isfinite(truth) & np.isfinite(height)
    available = np.isfinite(uncertainty)
    good = abs(height - truth) <= 0.05
    high = uncertainty > 0.05
    return {
        name: {
            "samples": int((paired & group).sum()),
            "over_5cm": int((paired & group & ~good).sum()),
        }
        for name, group in (
            ("above_5cm", available & high),
            ("at_most_5cm", available & ~high),
            ("insufficient_evidence", ~available),
        )
    }


def evaluate(mode, kind, *, drift=0.0, noise=0.0, seed=17, save_maps=False, output=OUT):
    cfg = patch_config("test", 9, KINDS.index(kind))
    front = TerrainWindows(100).front
    if mode.startswith("walk"):
        folder = RESULTS / "six_terrain_audit" / kind
        if mode == "walk_validation":
            if kind != "gaps":
                raise ValueError("The validation walking log is the trench replay")
            folder = RESULTS / "trench_validation"
        (rawpath,) = folder.glob("g1_walk_*_c??.npz")
        with (
            np.load(rawpath) as raw,
            np.load(rawpath.with_name(rawpath.stem + "_mujoco_maps.npz")) as maps,
        ):
            cfg = CourseConfig(**json.loads(str(raw["course_json"])))
            depth = raw["ranges"]
            t = maps["t"]
            step = maps["control_step"]
            np.testing.assert_array_equal(t, raw["t"][raw["camera_index"]])
            gt = maps["truth_pose"]
            est = gt if mode == "walk_truth" else maps["estimated_pose"]
            old = (
                (maps["dense_front_height"] + est[:, 2, None, None])
                if mode != "walk_truth" and "dense_front_origin_z" not in maps
                else None
            )
        with np.load(folder / "surface_truth.npz") as ref:
            truth = ref["front"]
        poses = est[:, :3]
        rotations, bases = map(np.stack, zip(*(heading(p) for p in est)))
        gt_basis = np.stack([heading(p)[1] for p in gt])
        gt_xyz = gt[:, :3]
    else:
        path = RESULTS / "upper_body_hover" / kind / "s_curve.npz"
        if mode == "combined":
            assert kind == "stepping_stones"
            path = RESULTS / "stone_edges/stepping_stones/s_curve_speed_bob.npz"
        with np.load(path) as d:
            gt_xyz = d["xyz"]
            t = d["t"]
            step = d["control_step"]
            yaw = d["yaw"]
            truth = d["front_truth_world"]
            depth = d["depth"]
            poses = gt_xyz.copy()
            poses[:, 1] += t * drift * 0.001
            rotations = np.stack(
                [yaw_rotation(a) for a in yaw + np.deg2rad(t * drift * 0.025)]
            )
            bases = rotations[:, :2, :2].transpose(0, 2, 1)
            gt_basis = np.stack([yaw_rotation(a)[:2, :2].T for a in yaw])
            old = (
                d["front_height"] + poses[:, 2, None, None]
                if not (drift or noise or "front_origin_z" in d)
                else None
            )
    refxy = front @ gt_basis[:, None, :, :] + gt_xyz[:, None, None, :2]
    zone = Surface(cfg).zone(refxy)
    rng = np.random.default_rng(seed)
    mapper = ShortTerrainMap(100)
    original = TerrainMemory(max_age_steps=100, cell_size=0.05)
    rays = camera_rays()
    heights = []
    baseline = []
    offsets = []
    spreads = []
    saved = {k: [] for k in ("front_valid", "front_age_s", "front_age_steps")}
    for j, (p, r, b, im) in enumerate(zip(poses, rotations, bases, depth)):
        if noise:
            im = im + noise * 0.001 * rng.standard_normal(im.shape)
        local = organized_points(rays, im, MOUNT)
        q = front @ b + p[:2]
        layers = mapper.sample_layers(local, p, r, b, q, t[j], step[j])
        h = layers.height
        spreads.append(layers.uncertainty_m)
        if save_maps:
            saved["front_valid"].append(layers.valid)
            saved["front_age_s"].append(layers.age_s.astype("f"))
            saved["front_age_steps"].append(layers.age_steps)
        heights.append(h)
        offsets.append(mapper.z_offset)
        if old is None:
            points = local.reshape(-1, 3)
            world = points[np.isfinite(points).all(axis=1)] @ r.T + p
            planar = (world[:, :2] - p[:2]) @ b.T
            original.update(
                world[
                    (planar[:, 0] >= 0) & (planar[:, 0] < 3) & (abs(planar[:, 1]) < 1.5)
                ],
                t[j],
                step[j],
            )
            baseline.append(original.sample(q, t[j], step[j])[0])
    if old is None:
        old = np.asarray(baseline)
    new = np.asarray(heights)
    stem = f"{mode}_{kind}" + (
        f"_d{drift:g}_n{noise:g}_s{seed}" if drift or noise else ""
    )
    report = {}
    for method, h in [("original", old), ("surface", new)]:
        m = score(h, truth, zone)
        common = zone & np.isfinite(old) & np.isfinite(new) & np.isfinite(truth)
        err = abs(h[common] - truth[common])
        origin = poses[:, 2] + np.array(offsets) if method == "surface" else poses[:, 2]
        rel_h = h - (origin - gt_xyz[:, 2])[:, None, None]
        rel = score(rel_h, truth, zone)
        m.update(
            within_5cm_pct=100 * (1 - m["over_5cm"] / m["paired"]),
            correct_of_supported_pct=100
            * (m["paired"] - m["over_5cm"])
            / m["supported"],
            void_false_pct=100 * m["finite_over_void"] / m["void"]
            if m["void"]
            else None,
            common_over_5cm=int((err > 0.05).sum()),
            common_n=len(err),
            relative_over_5cm=rel["over_5cm"],
            relative_p95_cm=rel["p95_cm"],
        )
        report[method] = m
    uncertainty = np.stack(spreads)
    report["surface"]["uncertainty_groups"] = uncertainty_counts(
        new, uncertainty, truth, zone
    )
    output.mkdir(exist_ok=True, parents=True)
    if save_maps:
        np.savez_compressed(
            output / (stem + ".npz"),
            time_s=t,
            control_step=step,
            new_world_height_m=new,
            front_height=(
                new - (poses[:, 2] + np.array(offsets))[:, None, None]
            ).astype("f"),
            front_uncertainty_m=uncertainty,
            front_origin_z=poses[:, 2] + np.array(offsets),
            **saved,
            old_world_height_m=old.astype("f"),
            true_world_height_m=truth,
            obstacle_zone=zone,
            map_origin_z_m=poses[:, 2] + np.array(offsets),
        )
    (output / (stem + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(
        stem,
        [
            (s["over_5cm"], round(s["coverage_pct"], 2), s["finite_over_void"])
            for s in report.values()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["walk", "walk_truth", "walk_validation", "hover", "combined"],
        required=True,
    )
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--drift", type=float, default=0)
    p.add_argument("--noise", type=float, default=0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--save-maps", action="store_true")
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    evaluate(
        a.mode,
        a.kind,
        drift=a.drift,
        noise=a.noise,
        seed=a.seed,
        save_maps=a.save_maps,
        output=a.output,
    )
