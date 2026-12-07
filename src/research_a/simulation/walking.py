"""G1 walking scene, ONNX controller and contact measurements."""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from research_a.robots.g1 import FEET_NAMES
from research_a.simulation.sensors import EDGE, STEP_HEIGHT
from research_a.terrains.generator import append_course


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
        # The online dynamics code also imports walking_scene, without the legacy policy.
        import onnxruntime as ort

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
