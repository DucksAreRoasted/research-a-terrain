"""Collect synchronized depth and proprioception from a freely walking G1."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort

from terrain_course import CourseConfig, KINDS, append_course
from g1_scene import CAMERA_HZ, EDGE, STEP_HEIGHT, MujocoCamera, camera_rays

PLAYGROUND = Path.home() / "LIFT-humanoid/mujoco_playground/mujoco_playground"
FEET_NAMES = ("left_foot", "right_foot")
SIM_DT = .002
CONTROL_DECIMATION = 10
CAMERA_DECIMATION = round(1 / (SIM_DT * CAMERA_HZ))


def walking_scene(playground, mesh_dir=None, *, step_features=False, course=None):
    xml_dir = playground / "_src/locomotion/g1/xmls"
    root = ET.parse(xml_dir / "g1_mjx_feetonly.xml").getroot()
    scene = ET.parse(xml_dir / "scene_mjx_feetonly_flat_terrain.xml").getroot()
    for parent in root.iter():
        for node in list(parent):
            if mesh_dir is None and (node.tag == "mesh" or "mesh" in node.attrib):
                parent.remove(node)
            elif node.tag == "mesh":
                node.set("file", str(mesh_dir / Path(node.get("file")).name))
    root.append(scene.find("keyframe"))
    world = root.find("worldbody")
    if course is not None:
        if step_features:
            raise ValueError("Select either a course or the featured single step")
        contact = root.find("contact")
        for pair in contact.findall("pair"):
            if "floor" in (pair.get("geom1"), pair.get("geom2")):
                contact.remove(pair)
        surfaces = append_course(root, course)
    else:
        ET.SubElement(world, "geom", name="floor", type="plane", size="5 4 0.05", rgba=".55 .60 .65 1")
        ET.SubElement(world, "geom", name="step", type="box", pos=f"{EDGE+1} 0 {STEP_HEIGHT/2}",
                      size=f"1 1 {STEP_HEIGHT/2}", rgba=".38 .55 .42 1")
        surfaces = ["step"]
        if step_features:
            features = ET.parse(Path(__file__).with_name("step_features.xml")).getroot()
            world.extend(features)
            surfaces.extend(geom.attrib["name"] for geom in features)
    for foot in FEET_NAMES:
        for surface in surfaces:
            ET.SubElement(root.find("contact"), "pair", geom1=foot, geom2=surface,
                          condim="3", friction="0.6 0.6")
    return ET.tostring(root, encoding="unicode")


class WalkController:
    def __init__(self, path, neutral, speed):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.policy = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.neutral = neutral.copy()
        self.action = np.zeros_like(neutral)
        self.phase = np.array([0., np.pi])
        self.command = [speed, 0., 0.]

    def apply(self, data):
        attitude = data.site("imu_in_pelvis").xmat.reshape(3, 3)
        obs = np.concatenate((data.sensor("local_linvel_pelvis").data,
                              data.sensor("gyro_pelvis").data, -attitude[2], self.command,
                              data.qpos[7:] - self.neutral, data.qvel[6:], self.action,
                              np.cos(self.phase), np.sin(self.phase)))
        self.action = self.policy.run(["continuous_actions"], {"obs": obs[None].astype("f")})[0][0]
        data.ctrl[:] = self.neutral + .5 * self.action
        self.phase += 2*np.pi*1.5*.02


def foot_loads(model, data, foot_ids, terrain_ids):
    loads = np.zeros(2)
    wrench = np.zeros(6)
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        foot = b if a in terrain_ids else a if b in terrain_ids else -1
        if foot in foot_ids:
            mujoco.mj_contactForce(model, data, i, wrench)
            loads[foot_ids[foot]] += max(0., wrench[0])
    return loads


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
    p.add_argument("--output", type=Path, default=Path("results/walking"))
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
        from terrain_library import patch_config
        import re
        match = re.fullmatch(r"(train|validation|test)_r(\d{2})_c(\d{2})", args.patch)
        if not match or args.difficulty is not None or args.seed is not None:
            p.error("--patch requires a valid fixed library ID and determines its own difficulty and seed")
        split,row,col = match.groups()
        try:
            course = patch_config(split,int(row),int(col))
        except ValueError as exc:
            p.error(str(exc))
    for angle in args.angles:
        collect(args.playground, angle, args.speed, args.output, args.step_features, course, args.spawn_site, args.patch)
