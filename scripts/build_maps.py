"""Paired maps from identical depth frames, with evaluation in the true robot frame."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from research_a.perception.frames import heading
from research_a.perception.memory import FEET, TerrainMemory
from research_a.perception.observations import DenseObservations
from research_a.perception.odometry import contact_switches, estimate
from research_a.perception.short_map import organized_points
from research_a.robots.g1 import CONTROL_DECIMATION, PLAYGROUND
from research_a.simulation.sensors import EDGE, MOUNT, STEP_HEIGHT, camera_rays
from research_a.simulation.walking import walking_scene
from research_a.terrains.generator import terrain_xml
from research_a.terrains.geometry import CourseConfig


def query_map(memory, local, pose, t, control_step=None, *, single_step_edge=True):
    rot, basis = heading(pose)
    memory.update(local @ rot.T + pose[:3], t, control_step)
    xy = FEET @ basis + pose[:2]
    height, age = memory.sample(xy, t, control_step)
    if not single_step_edge:
        return height, age, np.nan
    # Look for one upwards crossing in the walking direction using the same rule
    # in both maps. Unknown samples and ambiguous crossings stay missing.
    d = np.arange(-.4, .401, .005)
    profile, _ = memory.sample(pose[:2] + d[:, None]*basis[0], t, control_step)
    crossing = np.flatnonzero((profile[:-1] < STEP_HEIGHT/2) & (profile[1:] >= STEP_HEIGHT/2))
    edge = d[crossing[0]]+.0025 if crossing.size == 1 else np.nan
    return height, age, edge


def summarize(data):
    near = abs(data["truth_pose"][:, 0]-EDGE) <= .20
    terrain = data["terrain"][near]
    heights = data["heights"][near]
    valid = np.isfinite(heights)
    common = valid.all(axis=1)
    edge = data["edges"][near]
    edge_valid = np.isfinite(edge).all(axis=1)
    if not (common.any() and edge_valid.any()):
        raise ValueError("No paired observations in the edge evaluation window")
    report = dict(frames=int(near.sum()), samples=int(terrain.size), common=int(common.sum()),
                  common_edges=int(edge_valid.sum()))
    for j, name in enumerate(("truth", "estimated")):
        h = heights[:, j][common]
        diff = h-terrain[common]
        e = edge[edge_valid, j]-data["true_edge"][near][edge_valid]
        pose = data[("truth_pose", "estimated_pose")[j]][near]
        forward_x = np.array([heading(row)[1][0, 0] for row in pose])
        world_edge = pose[edge_valid, 0] + edge[edge_valid, j]*forward_x[edge_valid]
        z_error = pose[:, 2] - data["truth_pose"][near, 2]
        relative_diff = (heights[:, j] - terrain - z_error[:, None, None])[common]
        report[name] = dict(world_edge_x_mae_cm=100*np.mean(abs(world_edge-EDGE)),
                            relative_height_mae_cm=100*np.mean(abs(relative_diff)),
                            valid=int(valid[:, j].sum()), height_mae_cm=100*np.mean(abs(diff)),
                            height_max_cm=100*np.max(abs(diff)),
                            wrong_level=int(np.sum((h >= STEP_HEIGHT/2) != (terrain[common] > 0))),
                            edge_valid=int(np.isfinite(edge[:, j]).sum()), edge_mae_cm=100*np.mean(abs(e)),
                            edge_bias_cm=100*np.mean(e), edge_max_cm=100*np.max(abs(e)))
    err = data["estimated_pose"][near, :3]-data["truth_pose"][near, :3]
    angle = Rotation.from_quat(data["estimated_pose"][near, 3:], scalar_first=True).inv() * Rotation.from_quat(
        data["truth_pose"][near, 3:], scalar_first=True)
    report["pose_rmse_cm"] = (100*np.sqrt(np.mean(err**2,axis=0))).tolist()
    report["orientation_rmse_deg"] = float(np.rad2deg(np.sqrt(np.mean(angle.magnitude()**2))))
    report["paired_height_change_cm"] = 100*np.mean(abs(heights[:, 0]-heights[:, 1])[common])
    report["paired_edge_change_cm"] = 100*np.mean(abs(edge[edge_valid, 0]-edge[edge_valid, 1]))
    return report


def feature_heights(model, xy, terrain):
    # Vertical rays from above the static features give their top surfaces.
    for i in range(model.ngeom):
        if not model.geom(i).name.startswith("step_"):
            continue
        rotation = Rotation.from_quat(model.geom_quat[i], scalar_first=True).as_matrix().ravel()
        for index in np.ndindex(terrain.shape):
            dist = mujoco.mju_rayGeom(model.geom_pos[i], rotation, model.geom_size[i],
                                     np.r_[xy[index], 1.], np.array([0., 0., -1.]), model.geom_type[i])
            if dist >= 0:
                terrain[index] = max(terrain[index], 1. - dist)


def evaluate(path, playground, renderer="mujoco", max_age_steps=100, dense_local=False, foothold_margin_cm=None):
    with np.load(path) as f:
        raw = dict(f)
    featured = bool(raw.get("step_features", False))
    settings = json.loads(str(raw.get("course_json", "null")))
    course = CourseConfig(**settings) if settings else None
    if course:
        truth_model = mujoco.MjModel.from_xml_string(terrain_xml(course))
        truth_data = mujoco.MjData(truth_model)
        mujoco.mj_forward(truth_model, truth_data)
    xml = walking_scene(playground, step_features=featured, course=course)
    model = mujoco.MjModel.from_xml_string(xml)
    support = contact_switches(raw["foot_load"])
    estimated = estimate(model, raw["t"], raw["q"], raw["gyro"], raw["accel"], support, raw["initial_pose"])
    margin = None if foothold_margin_cm is None else foothold_margin_cm / 100
    if margin is not None and (not np.isfinite(margin) or margin < 0):
        raise ValueError("Foothold margin must be finite and nonnegative")
    dense = DenseObservations(model, max_age_steps, foothold_margin_m=margin) if dense_local or margin is not None else None
    indices = raw["camera_index"]
    rays = camera_rays()
    ranges = raw["ranges"]
    if renderer == "newton":
        from research_a.simulation.sensors import NewtonCamera
        camera = NewtonCamera(xml, rays, "cuda:0")
        ranges = [camera.capture_pose(raw["truth_pose"][i], raw["q"][i]) for i in indices]
    steps = raw.get("control_step", np.arange(len(raw["t"])) // CONTROL_DECIMATION)
    memories = [TerrainMemory(max_age_steps=max_age_steps) for _ in range(2)]
    data = dict(t=raw["t"][indices], truth_pose=raw["truth_pose"][indices],
                estimated_pose=estimated[indices], heights=[], ages=[], edges=[], terrain=[], true_edge=[])
    for i, image in zip(indices, ranges, strict=True):
        valid = (image > .05) & (image < 4)
        local = MOUNT + rays[valid]*image[valid, None]
        if dense:
            rotation,basis = heading(estimated[i])
            for key, value in dense.sample(organized_points(rays,image,MOUNT),estimated[i],raw["q"][i],raw["t"][i],steps[i],rotation,basis).items():
                data.setdefault("dense_"+key, []).append(value)
        local = local[(local[:, 0] >= .35) & (local[:, 0] <= 1.75) & (abs(local[:, 1]) <= .4)]
        truth = raw["truth_pose"][i]
        results = [query_map(mem, local, pose, raw["t"][i], steps[i], single_step_edge=course is None)
                   for mem, pose in zip(memories, (truth, estimated[i]), strict=True)]
        for key, values in zip(("heights","ages","edges"), zip(*results), strict=True):
            data[key].append(values)
        _, basis = heading(truth)
        xy = FEET @ basis + truth[:2]
        if course:
            # This separate reference scene contains only static course surfaces.
            heights = []
            for point in xy.reshape(-1, 2):
                dist = mujoco.mj_ray(truth_model, truth_data, np.r_[point, course.size[0]],
                                     np.array([0., 0., -1.]), None, True, -1, np.empty(1, np.int32))
                heights.append(course.size[0] - dist if dist >= 0 else np.nan)
            data["terrain"].append(np.reshape(heights, xy.shape[:-1]))
        else:
            data["terrain"].append(((xy[...,0] >= EDGE) & (xy[...,0] <= EDGE+2)
                                    & (abs(xy[...,1]) <= 1))*STEP_HEIGHT)
            if featured:
                feature_heights(model, xy, data["terrain"][-1])
            data["true_edge"].append((EDGE-truth[0])/basis[0,0])
    data = {k:np.asarray(v) for k,v in data.items()}
    if margin is not None:
        data["foothold_margin_cm"] = foothold_margin_cm
    if course:
        # The single-step front-edge metric has no general definition on these courses.
        del data["edges"], data["true_edge"]
    prefix = path.with_name(path.stem+"_"+renderer+"_maps")
    np.savez_compressed(prefix.parent / (prefix.name + ".npz"), **data, control_step=steps[indices], max_age_steps=max_age_steps, support=support, pose_500hz=estimated)
    if course:
        h = data["heights"][:, 1]
        truth = data["terrain"]
        valid = np.isfinite(h) & np.isfinite(truth)
        summary = dict(course=settings, frames=len(h), supported_queries=int(np.isfinite(truth).sum()),
                       paired_heights=int(valid.sum()), void_queries=int(np.isnan(truth).sum()),
                       finite_over_void=int((np.isfinite(h) & np.isnan(truth)).sum()),
                       height_mae_cm=float(np.mean(abs(h[valid]-truth[valid]))*100) if valid.any() else None)
    else:
        summary = summarize(data)
    summary["status"] = str(raw["status"])
    summary["duration_s"] = raw["t"][-1]
    (prefix.parent / (prefix.name + ".json")).write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--renderer", choices=["mujoco","newton"], default="mujoco")
    p.add_argument("--playground", type=Path, default=PLAYGROUND)
    p.add_argument("--foothold-margin-cm", type=float, help="Also generate a dense per-foot exclusion mask with this margin")
    p.add_argument("--dense-local", action="store_true", help="Add 3 m frontal and 0.8 m per-foot depth maps")
    p.add_argument("--max-age-steps", type=int, default=100)
    args = p.parse_args()
    if args.max_age_steps < 0:
        p.error("--max-age-steps must be nonnegative")
    for path in args.logs:
        print(path, json.dumps(evaluate(path, args.playground, args.renderer, args.max_age_steps, args.dense_local, args.foothold_margin_cm), indent=2))
