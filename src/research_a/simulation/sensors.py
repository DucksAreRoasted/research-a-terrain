"""G1 kinematic replay and native range sensors for a shared MJCF scene."""

import xml.etree.ElementTree as ET

import numpy as np

EDGE, STEP_HEIGHT = 1.037, 0.12
WIDTH, HEIGHT = 128, 80
CAMERA_HZ = 10
MOUNT = np.array([0.15, 0.0, 0.35])  # virtual mount, relative to the pelvis


def scene_xml(path):
    root = ET.parse(path).getroot()
    # Use the same primitive collision geometry in both range sensors.
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and "mesh" in child.attrib):
                parent.remove(child)
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="ground", type="box", pos="0 0 -0.05", size="5 4 0.05")
    ET.SubElement(world, "geom", name="step", type="box", pos=f"{EDGE+1} 0 {STEP_HEIGHT/2}",
                  size=f"1 1 {STEP_HEIGHT/2}")
    return ET.tostring(root, encoding="unicode")


def camera_rays():
    # Pixel centres projected through a virtual pinhole, 56 degree vertical FOV.
    v, u = np.indices((HEIGHT, WIDTH))
    f = HEIGHT / (2 * np.tan(np.deg2rad(28)))
    left = (WIDTH / 2 - u - 0.5) / f
    up = (HEIGHT / 2 - v - 0.5) / f
    c, s = np.cos(np.deg2rad(47)), np.sin(np.deg2rad(47))
    rays = np.stack((c + s*up, left, -s + c*up), axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class MujocoCamera:
    def __init__(self, xml, rays):
        import mujoco
        self.model = xml if isinstance(xml, mujoco.MjModel) else mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.rays = rays
        self.ids = np.empty(HEIGHT * WIDTH, np.int32)
        self.dist = np.empty(HEIGHT * WIDTH)

    def capture(self, xyz, yaw):
        import mujoco
        self.data.qpos[:7] = [*xyz, np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        mujoco.mj_forward(self.model, self.data)
        return self.capture_current()

    def capture_current(self):
        pelvis = self.data.body("pelvis")
        return self.capture_at(pelvis.xpos, pelvis.xmat.reshape(3, 3))

    def capture_at(self, position, rotation):
        """Read from a prescribed pelvis pose in the current MuJoCo scene."""
        import mujoco

        origin = position + rotation @ MOUNT
        dirs = (self.rays @ rotation.T).ravel()
        mujoco.mj_multiRay(self.model, self.data, origin, dirs, None, True, -1,
                           self.ids, self.dist, None, self.dist.size, 5.)
        # Remove robot returns after raycasting, preserving self-occlusion.
        terrain = (self.ids >= 0) & (self.model.geom_bodyid[self.ids] == 0)
        return np.where(terrain, self.dist, np.nan).reshape(HEIGHT, WIDTH)


class NewtonCamera:
    def __init__(self, xml, rays, device):
        import newton
        import warp as wp
        from newton.sensors import SensorCamera
        builder = newton.ModelBuilder()
        builder.add_mjcf(xml, parse_sites=False, force_show_colliders=True)
        self.model = builder.finalize(device=device)
        self.state = self.model.state()
        self.pelvis = next(i for i, label in enumerate(self.model.body_label)
                           if label.split("/")[-1] == "pelvis")
        self.q = self.model.joint_q.numpy()
        self.cam = SensorCamera(self.model, load_textures=False)
        bundle = np.zeros((HEIGHT, WIDTH, 1, 2, 3), np.float32)
        bundle[:, :, 0, 1] = rays
        self.rays = wp.array(bundle, dtype=wp.vec3, device=device)
        self.depth = self.cam.allocate_image_depth(1, WIDTH, HEIGHT)
        self.ids = self.cam.allocate_image_shape_index(1, WIDTH, HEIGHT)
        self.terrain = [i for i, label in enumerate(self.model.shape_label)
                        if label.split("/")[-1] in ("ground", "floor", "step")
                        or label.split("/")[-1].startswith(("step_", "terrain_"))]

    def capture(self, xyz, yaw):
        return self.capture_pose([*xyz, np.cos(yaw/2), 0., 0., np.sin(yaw/2)])

    def capture_pose(self, pose_wxyz, joints=None):
        import newton
        import warp as wp
        self.q[:7] = [*pose_wxyz[:3], *pose_wxyz[4:7], pose_wxyz[3]]
        if joints is not None:
            self.q[7:] = joints
        self.state.joint_q.assign(self.q)
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.model.bvh_refit_shapes(self.state)
        pose = wp.transform(*np.split(self.state.body_q.numpy()[self.pelvis], [3]))
        origin = wp.transform_point(pose, wp.vec3(*MOUNT))
        cam_pose = wp.transform(origin, wp.transform_get_rotation(pose))
        transforms = wp.array([cam_pose], dtype=wp.transform, device=self.model.device)
        self.cam.update(self.state, transforms, self.rays, depth_image=self.depth, shape_index_image=self.ids)
        return np.where(np.isin(self.ids.numpy()[0], self.terrain), self.depth.numpy()[0], np.nan)
