"""The shared height geometry must preserve physical gaps and mesh heights."""

import mujoco
import numpy as np
import torch

from research_a.online.terrain_course import TerrainCourse, course_specs
from research_a.models.rollout import unpack
from research_a.online.actions import JointTargets
from research_a.online.dynamics import FlatGeometry
from research_a.online.env import flat_model
from research_a.online.terrain_course import CourseGeometry


def test_course_truth_matches_mujoco_rays_without_a_floor():
    atlas = TerrainCourse(course_specs("validation", [0]), pit_floor=False)
    scene = mujoco.MjSpec()
    atlas.add_to(scene)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(2108)
    points = atlas.origins[:, None, :2] + rng.uniform(
        [0.02, 0.02], [7.98, 7.98], (6, 256, 2)
    )
    truth, covered = atlas.lookup("cpu").query(
        torch.tensor(points, dtype=torch.float32)
    )
    rays = np.empty((6, 256))
    for i, row in enumerate(points):
        for j, (x, y) in enumerate(row):
            rays[i, j] = mujoco.mj_ray(
                model,
                data,
                np.array([x, y, 3]),
                np.array([0.0, 0, -1]),
                None,
                1,
                -1,
                np.array([-1], dtype=np.int32),
            )
    hit = rays >= 0
    np.testing.assert_array_equal(covered.numpy(), hit)
    np.testing.assert_allclose(truth.numpy()[hit], 3 - rays[hit], atol=1e-5)
    assert (~hit[2]).sum() > 0  # Gaps
    assert (~hit[3]).sum() > 0  # Stepping stones


def test_flat_launch_preserves_e6_world_model_inputs():
    atlas = TerrainCourse(course_specs("train", [0]))
    world = flat_model()
    joints = JointTargets(world, "cpu", tgi_pose=True)
    reference = FlatGeometry(world, "cpu")
    terrain = CourseGeometry(world, "cpu", atlas.lookup("cpu"))
    raw = torch.tensor(world.key("init_state").qpos, dtype=torch.float32)
    raw[2] = 0.78
    raw[7:] = joints.default
    raw = torch.cat((raw, raw.new_zeros(35))).expand(6, -1).clone()
    raw[:, :2] = torch.tensor(atlas.origins[:, :2]) + raw.new_tensor([0.30, 4.0])
    state = unpack(raw)
    controls = joints.default.expand(6, -1)
    torch.testing.assert_close(
        terrain.features(state, controls, controls),
        reference.features(state, controls, controls),
    )
