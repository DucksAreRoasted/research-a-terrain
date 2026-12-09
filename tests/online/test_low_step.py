"""Shared oracle geometry must match the actual single-step collider."""

import unittest
from importlib.util import find_spec

if find_spec("mjlab") and find_spec("torch"):
    import mujoco
    import numpy as np
    import torch

    from research_a.models.rollout import unpack
    from research_a.online.actions import JointTargets
    from research_a.online.env import flat_model
    from research_a.online.low_step import (
        LandingStepDynamics,
        LowStep,
        RiserStepDynamics,
        StepActor,
        StepGeometry,
    )
    from research_a.online.replay import FRAME, HISTORY


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class LowStepTests(unittest.TestCase):
    def test_swept_riser_checks_clearance_not_just_forward_position(self):
        terrain = LowStep()
        geo = StepGeometry(flat_model(terrain=terrain), "cpu", terrain)
        before = torch.tensor([[[-0.08, 0.0, 0.02], [-0.08, 0.0, 0.13]]]).unsqueeze(2)
        after = before.clone()
        after[..., 0] += 0.16
        swept = geo.swept_front(before, after)
        self.assertGreater(float(swept[0, 0]), 0.90)
        self.assertLess(float(swept[0, 1]), 0.02)
        self.assertLess(float(geo.front_feasibility(before)[0, 0]), 0.05)
        self.assertLess(float(geo.front_feasibility(after)[0, 0]), 0.05)

    def test_collision_calibration_preserves_motion_and_top_support(self):
        terrain = LowStep()
        model = flat_model(terrain=terrain)
        geometry = StepGeometry(model, "cpu", terrain)
        joints = JointTargets(model, "cpu", tgi_pose=True)
        raw = torch.zeros(1, 71)
        raw[:, :36] = torch.tensor(model.key("init_state").qpos)
        state = unpack(raw)
        target = joints.default[None]
        reference = LandingStepDynamics().eval()
        calibrated = RiserStepDynamics().eval()
        calibrated.load_state_dict(reference.state_dict(), strict=False)
        with torch.no_grad():
            calibrated.riser_readout[-1].bias.fill_(1)
            baseline = reference.transition(state, geometry, target, target)
            output = calibrated.transition(state, geometry, target, target)
        for a, b in zip(baseline[0], output[0], strict=True):
            torch.testing.assert_close(a, b)
        for a, b in zip(baseline[1:4], output[1:4], strict=True):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(baseline[-1][:, 1], output[-1][:, 1])
        torch.testing.assert_close(baseline[-1][:, 0] + 1, output[-1][:, 0])

    def test_terrain_matches_mujoco_and_changes_both_inputs(self):
        terrain = LowStep()
        model = flat_model(terrain=terrain)
        data = mujoco.MjData(model)
        data.qpos[0] = -3
        mujoco.mj_forward(model, data)
        xy = torch.tensor([[-0.03, 0], [0.03, 0], [0.3, 0.7], [1.42, 0]])
        heights = terrain.height(xy)
        for pos, height in zip(xy.numpy(), heights, strict=True):
            hit = np.zeros(1, dtype=np.int32)
            d = mujoco.mj_ray(
                model,
                data,
                np.array([*pos, 1.0]),
                np.array([0.0, 0.0, -1.0]),
                None,
                True,
                -1,
                hit,
            )
            self.assertAlmostEqual(1 - d, float(height), places=6)

        geo = StepGeometry(model, "cpu", terrain)
        raw = torch.zeros(2, 71)
        raw[:, :36] = torch.tensor(model.key("init_state").qpos)
        raw[:, 0] = torch.tensor([-2.0, -0.22])
        joints = JointTargets(model, "cpu", tgi_pose=True)
        target = joints.default.expand(2, -1)
        body = unpack(raw)
        observed = geo.observations(body)
        features = geo.features(body, target, target)
        self.assertEqual(observed.shape, (2, 70))
        self.assertEqual(features.shape, (2, 264))
        # First 35 pelvis heights are the same point queries in both paths.
        physical = features[:, 129:164]
        torch.testing.assert_close(observed[:, :35], physical)
        self.assertGreater((observed[1] - observed[0]).abs().max(), 0.05)

        actor = StepActor({"normalize": True})
        with torch.no_grad():
            actor.terrain_residual.weight[:, :35].fill_(0.1)
        history = torch.zeros(2, HISTORY, FRAME)
        mask = torch.ones(2, HISTORY, dtype=torch.bool)
        command = torch.tensor([[0.5, 0.0, 0.0]]).expand(2, -1)
        out = actor.mean(history, mask, command, observed)
        self.assertEqual(history.shape[1], 5)
        self.assertGreater((out[1] - out[0]).abs().max(), 0.01)
