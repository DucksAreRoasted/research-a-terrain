"""Optional mjlab tests. The CPU-only project environment must still discover tests."""

import unittest
from importlib.util import find_spec

import numpy as np

HAS_STACK = all(find_spec(p) is not None for p in ("mjlab", "mujoco_warp", "torch"))


@unittest.skipUnless(HAS_STACK, "Requires the isolated mjlab runtime")
class TestJointTargets(unittest.TestCase):
    def test_flat_scene_and_order(self):
        import mujoco
        import torch

        from research_a.online.actions import JointTargets
        from research_a.online.env import flat_model

        m = flat_model()
        self.assertEqual(
            np.flatnonzero(m.geom_bodyid == 0).tolist(), [m.geom("ground").id]
        )
        self.assertEqual(m.geom("ground").type[0], mujoco.mjtGeom.mjGEOM_PLANE)
        j = JointTargets(m, "cpu")
        for i, name in enumerate(j.names):
            joint = m.joint(name)
            self.assertEqual(joint.qposadr[0], 7 + i)
            self.assertEqual(m.actuator_trnid[j.joint_from_ctrl[i], 0], joint.id)
        torch.testing.assert_close(
            j.from_controls(j.controls(torch.eye(29))), torch.eye(29)
        )
        np.testing.assert_allclose(
            j.controls(j.default), m.key("init_state").ctrl, atol=1e-7
        )

    def test_scale_limits_and_gradients(self):
        import torch

        from research_a.online.actions import JointTargets
        from research_a.online.env import flat_model

        m = flat_model()
        a = np.flatnonzero(m.actuator_trnid[:, 0] == 1).item()
        m.actuator_ctrllimited[a] = True
        q = m.key("init_state").qpos[7]
        m.actuator_ctrlrange[a] = [q - 0.02, q + 0.02]
        j = JointTargets(m, "cpu")
        x = torch.zeros(29, requires_grad=True)
        j.controls(j.targets(x)).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 0.25))
        for sign in (1, -1):
            y = j.targets(torch.full((29,), sign * 2.0))
            self.assertAlmostEqual(float(y[0]), q + sign * 0.02, places=6)
            self.assertTrue(((j.lower <= y) & (y <= j.upper)).all())
            torch.testing.assert_close(y, j.targets(torch.full((29,), float(sign))))
        with self.assertRaises(ValueError):
            j.targets(torch.zeros(28))


@unittest.skipUnless(HAS_STACK, "Requires the isolated mjlab runtime")
class TestFlatCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("Requires CUDA")
        from research_a.online.env import FlatG1

        cls.env = FlatG1(4, max_steps=6)

    def setUp(self):
        self.env.reset()

    def test_reset_matches_fresh_and_preserves_neighbors(self):
        import torch

        e = self.env
        cmd = torch.full_like(e.ctrl, 0.05)
        fresh = e.step(cmd)[0]
        for _ in range(3):
            e.step(cmd)
        before, episodes = e.state(), e.episode.clone()
        ids = torch.tensor([3, 1, 1], device=e.device)
        e.reset(ids)
        torch.testing.assert_close(e.state()[::2], before[::2], atol=0, rtol=0)
        self.assertEqual((e.episode - episodes).tolist(), [0, 1, 0, 1])
        self.assertEqual(e.steps.tolist(), [4, 0, 4, 0])
        self.assertEqual(e.time[1::2].tolist(), [0.0, 0.0])
        torch.testing.assert_close(e.ctrl[1], e.joints.controls(e.joints.default))
        next_state, targets, _, _ = e.step(cmd)
        torch.testing.assert_close(next_state[1::2], fresh[1::2], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(e.joints.from_controls(e.ctrl), targets)
        self.assertEqual(e.steps.tolist(), [5, 1, 5, 1])

    def test_terminal_state_and_timeout(self):
        import torch

        e = self.env
        cmd = torch.zeros_like(e.ctrl)
        for _ in range(5):
            _, _, fall, timeout = e.step(cmd)
            self.assertFalse((fall | timeout).any())
        e.qpos[0, 2] = 0.4
        s, _, fall, timeout = e.step(cmd)
        self.assertEqual(fall.tolist(), [True, False, False, False])
        self.assertEqual(timeout.tolist(), [False, True, True, True])
        e.reset()
        self.assertLess(float(s[0, 2]), 0.5)
        self.assertEqual(e.steps.tolist(), [0] * 4)

    def test_bad_inputs_do_not_advance(self):
        import torch

        e = self.env
        with self.assertRaises(IndexError):
            e.reset(torch.tensor([-1], device=e.device))
        with self.assertRaises(ValueError):
            e.step(torch.full_like(e.ctrl, float("nan")))
        with self.assertRaises(ValueError):
            e.step(torch.zeros_like(e.ctrl[:1]))
        self.assertFalse(e.steps.any())
