import mujoco
import numpy as np
import pytest
import torch

from research_a.models.rollout import unpack
from research_a.online.actions import JointTargets
from research_a.online.course_reward import TerrainReward
from research_a.online.env import flat_model
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, course_specs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU PSTM")
def test_scans_match_torso_fk_and_independent_grid():
    model = flat_model()
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("init_state").qpos
    data.qpos[2] = .8
    data.qpos[3:7] = [.9, .1, -.2, .3]
    data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
    data.qpos[19:22] = [.3, -.2, .1]
    mujoco.mj_forward(model, data)
    torso = data.body("torso_link")
    origin, rot = torso.xpos.copy(), torso.xmat.reshape(3, 3)
    raw = torch.tensor(np.r_[data.qpos, data.qvel], device="cuda", dtype=torch.float32)[None]
    sensor = GpuCourseDepth(TerrainCourse(course_specs("validation", [1])), 1, "cuda",
                            query_layout="tgi", fpm_online=True, command=lambda s: s[0]*0)
    class Surface:
        def read(self, refs, xy):
            return .3*xy[..., 0] - .2*xy[..., 1], None
    sensor.surfaces = Surface()
    centers = np.array([[.35, .13], [1.2, -.21]])
    sensor.predictor.net[-1].weight.zero_()
    sensor.predictor.net[-1].bias.copy_(raw.new_tensor(centers.flatten()))
    sensor.fpm_active.fill_(True)
    observed, valid = sensor.features(unpack(raw), None)
    pelvis = data.body("pelvis")
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    xy_rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    expected = []
    for center in centers:
        world = pelvis.xpos + pelvis.xmat.reshape(3, 3)[:, :2] @ center
        relative = rot.T @ (world - origin)
        cell = np.rint((relative[:2] + [.8, .5]) / .05)
        expected.extend(center)
        for i in range(-3, 4):
            for j in range(-3, 4):
                local = .05*np.clip(cell + [i, j], 0, [32, 20]) - [.8, .5]
                x, y = origin[:2] + xy_rot @ local
                expected.append(origin[2] - .3*x + .2*y - .5)
    np.testing.assert_allclose(observed.cpu()[0], np.clip(expected, -1, 1), atol=1e-5)
    assert int(valid) == 98


def test_pit_termination_and_privileged_value_features():
    atlas = TerrainCourse([list(course_specs("validation", [9]))[2]])
    model = flat_model()
    joints = JointTargets(model, "cpu", tgi_pose=True)
    geo = CourseGeometry(model, "cpu", atlas.lookup("cpu"))
    reward = TerrainReward(geo, joints, tgi=True)
    raw = torch.tensor(np.r_[model.key("init_state").qpos, np.zeros(35)], dtype=torch.float32).repeat(501, 1)
    raw[:, 0] = torch.linspace(2.2, 6.8, len(raw))
    raw[:, 1] = 4
    state = unpack(raw)
    foot = geo.feet(state)[0]
    # Isolate a single foot approaching the bottom while keeping the pelvis upright.
    geo.feet = lambda st: (foot + foot.new_tensor([0, 0, -.65]), torch.eye(3).expand(len(raw), 2, 3, 3))
    height, margin, clearance, pit = reward.margins(state)
    hit = ((pit > .99) & (clearance < .05)).any(-1)
    safe = (pit == 0).all(-1)
    assert hit.any() and safe.any() and (margin > .3).all()
    hard = reward.termination(state, soft=False)
    assert hard[hit].all() and not hard[safe].any()
    assert reward.termination(state, soft=True)[hit].min() > .5
    raw.requires_grad_()
    state = unpack(raw)
    contacts = raw.new_zeros(len(raw), 2)
    cmd = raw.new_zeros(len(raw), 3)
    value_input = reward.critic_features(state, contacts, cmd)
    assert value_input.shape == (len(raw), 189)
    changed = reward.critic_features(state, contacts + 1, cmd) - value_input
    torch.testing.assert_close(changed[:, 138:140], torch.ones_like(contacts))
    value_input[:, -40:].sum().backward()
    assert raw.grad[:, 0].abs().max() > .1
    # Crossing the local terrain threshold must terminate even above an open pit.
    raw = raw.detach()
    raw[:, 2] = .25
    assert reward.termination(unpack(raw), soft=False).all()
