"""Collect synchronized depth and proprioception from a freely walking G1."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from research_a.paths import RESULTS
from research_a.robots.g1 import CONTROL_DECIMATION, FEET_NAMES, PLAYGROUND, SIM_DT
from research_a.simulation.sensors import (
    CAMERA_HZ,
    EDGE,
    MujocoCamera,
    camera_rays,
)
from research_a.simulation.walking import WalkController, foot_loads, walking_scene
from research_a.terrains.geometry import KINDS, CourseConfig

CAMERA_DECIMATION = round(1 / (SIM_DT * CAMERA_HZ))


def collect(playground, angle, speed, output, step_features=False, course=None, spawn_site=None, patch_id=None):
    cam = MujocoCamera(walking_scene(playground, step_features=step_features, course=course), camera_rays())
    model, data = cam.model, cam.data
    key = model.keyframe("knees_bent")
    mujoco.mj_resetDataKeyframe(model, data, key.id)
    yaw = np.deg2rad(angle)
    data.qpos[:2] = [0., 0.] if course else [-.35, (-.35-EDGE)*np.tan(yaw)]
    if spawn_site is not None:
        data.qpos[:2] = model.site(spawn_site).pos[:2]
    data.qpos[3:7] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
    initial_pose = data.qpos[:7].copy()
    ctrl = WalkController(playground/"experimental/sim2sim/onnx/g1_policy.onnx", key.qpos[7:], speed)
    feet = {model.geom(name).id: i for i, name in enumerate(FEET_NAMES)}
    terrain = set(np.flatnonzero(model.geom_bodyid == 0))
    log = {k: [] for k in ("t", "q", "truth_pose", "gyro", "accel", "foot_load", "camera_index", "ranges")}
    if patch_id:
        log.update(foot_center_world=[], interval_joint_target=[])
    feature_ids = {i for i in range(model.ngeom) if model.geom(i).name.startswith("step_")}
    terrain.update(feature_ids)
    feature_load = []
    status = "timeout"
    length = course.size[0] if course else 0.
    if course and course.kind == "atlas":
        length *= 3
    finish_x = length - 1.05 if course else EDGE+.75
    duration = max(8., 2*length/max(abs(speed), .25)) if course else 8.
    for i in range(round(duration/SIM_DT)+1):
        # mj_step integrates qpos after computing sensors. Forward again so kinematics,
        # IMU, contacts and depth all describe this timestamp under the held control.
        mujoco.mj_forward(model, data)
        log["t"].append(data.time)
        log["q"].append(data.qpos[7:].copy())
        log["truth_pose"].append(data.qpos[:7].copy())
        log["accel"].append(data.sensor("accelerometer_pelvis").data.copy())
        log["gyro"].append(data.sensor("gyro_pelvis").data.copy())
        log["foot_load"].append(foot_loads(model, data, feet, terrain))
        if patch_id:
            log["foot_center_world"].append(data.geom_xpos[list(feet)].copy())
        if step_features:
            feature_load.append(foot_loads(model, data, feet, feature_ids))
        if i % CAMERA_DECIMATION == 0:
            log["camera_index"].append(i)
            log["ranges"].append(cam.capture_current().astype("f"))
        if data.qpos[2] < .5 or data.body("pelvis").xmat.reshape(3,3)[2,2] < .65:
            status = "lost upright posture"
            break
        if data.qpos[0] > finish_x:
            status = "passed evaluation window"
            break
        if i % CONTROL_DECIMATION == 0:
            ctrl.apply(data)
        if patch_id:
            log["interval_joint_target"].append(data.ctrl.copy())
        mujoco.mj_step(model, data)
    if patch_id:
        # Targets label transitions between successive recorded states.
        log["interval_joint_target"] = log["interval_joint_target"][:len(log["t"]) - 1]
    output.mkdir(parents=True, exist_ok=True)
    suffix = "_featured" if step_features else ""
    if course:
        suffix = f"_{course.kind}_d{course.difficulty:g}_s{course.seed}"
    if spawn_site:
        suffix += f"_{spawn_site}"
    if patch_id:
        suffix = f"_{patch_id}"
    path = output/f"g1_walk_{angle:g}deg{suffix}.npz"
    np.savez_compressed(path, **log, camera_hz=CAMERA_HZ, patch_id=patch_id or "", step_features=step_features, feature_load=feature_load,
                        control_step=np.arange(len(log["t"])) // CONTROL_DECIMATION,
                        course_json=json.dumps(asdict(course) if course else None),
                        initial_pose=initial_pose, status=status, speed=speed, yaw_deg=angle)
    print(path, status, "duration", round(data.time,3), "final xyz", data.qpos[:3])
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--playground", type=Path, default=PLAYGROUND)
    p.add_argument("--angles", nargs="+", type=float, default=[0., 20.])
    p.add_argument("--speed", type=float, default=.55)
    p.add_argument("--output", type=Path, default=RESULTS / "walking")
    scene = p.add_mutually_exclusive_group()
    scene.add_argument("--step-features", action="store_true")
    scene.add_argument("--terrain", choices=(*KINDS, "atlas"))
    scene.add_argument("--patch", help="Library patch ID, e.g. train_r05_c04")
    p.add_argument("--spawn-site", help="Atlas reset site, e.g. spawn_stairs_1")
    p.add_argument("--difficulty", type=float)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.spawn_site and (args.terrain != "atlas" or args.spawn_site not in
                            {f"spawn_{kind}_{row}" for kind in KINDS for row in range(3)}):
        p.error("--spawn-site requires --terrain atlas and a valid atlas start site")
    difficulty = args.difficulty if args.difficulty is not None else (1. if args.terrain == "atlas" else .5)
    course = CourseConfig(args.terrain,difficulty,7 if args.seed is None else args.seed) if args.terrain else None
    if args.patch:
        from research_a.terrains.library import config_from_id

        if args.difficulty is not None or args.seed is not None:
            p.error("--patch determines its own difficulty and seed")
        try:
            course = config_from_id(args.patch)
        except ValueError as exc:
            p.error(str(exc))
    for angle in args.angles:
        collect(args.playground, angle, args.speed, args.output, args.step_features, course, args.spawn_site, args.patch)
