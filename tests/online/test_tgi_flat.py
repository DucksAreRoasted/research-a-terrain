import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from research_a.online.tgi_flat import foot_terms, update_commands


@unittest.skipUnless(find_spec("torch"), "Requires torch")
class FlatRewardTests(unittest.TestCase):
    def test_threshold_and_support(self):
        cmd = torch.tensor([[0.2, 0, 0], [0.201, 0, 0], [0, 0, 0.3]])
        contact = torch.tensor([[1.0, 0.0]]).repeat(3, 1).requires_grad_()
        vel = torch.zeros(3, 2, 2)
        gap = torch.zeros(3, 2, 15)
        score = foot_terms(cmd, contact, vel, gap)
        torch.testing.assert_close(score[1:] - score[0], torch.full((2,), 0.25))
        score.sum().backward()
        self.assertTrue(contact.grad.isfinite().all())
        still = torch.zeros_like(cmd)
        self.assertTrue(
            (
                foot_terms(still, torch.ones_like(contact), vel, gap)
                > foot_terms(still, contact, vel, gap)
            ).all()
        )

    def test_clearance_slip_and_tilt(self):
        cmd = torch.tensor([[0.5, 0, 0]])
        contact = torch.tensor([[1.0, 0.0]])
        velocity = torch.zeros(1, 2, 2)
        gap = torch.full((1, 2, 15), 0.1)
        base = foot_terms(cmd, contact, velocity, gap)
        velocity[0, 1, 0] = 1
        torch.testing.assert_close(foot_terms(cmd, contact, velocity, gap), base)
        gap[0, 1, 4] = 0
        torch.testing.assert_close(foot_terms(cmd, contact, velocity, gap), base - 0.2)
        velocity[0, 0, 0] = 1
        torch.testing.assert_close(foot_terms(cmd, contact, velocity, gap), base - 0.3)
        gap[0, 0, 0] = 0.15
        self.assertLess(foot_terms(cmd, contact, velocity, gap), base - 0.3)

    def test_command_distribution_and_hold(self):
        cmd, target = torch.zeros(4096, 3), torch.zeros(4096)
        state = torch.zeros(4096, 71)
        state[:, 3] = 1
        rng = torch.Generator().manual_seed(19)
        steps = torch.zeros(4096, dtype=torch.long)
        update_commands(cmd, target, state, steps, rng)
        saved = cmd.clone()
        self.assertTrue((cmd.abs() <= torch.tensor([1.0, 0.5, 1.0])).all())
        self.assertGreater((cmd[:, :2].norm(dim=1) > 0.2).float().mean(), 0.8)
        self.assertGreater((cmd == 0).all(1).sum(), 10)
        update_commands(cmd, target, state, steps + 499, rng)
        torch.testing.assert_close(cmd, saved)
        update_commands(cmd, target, state, steps + 500, rng)
        self.assertFalse(torch.equal(cmd, saved))


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class GeometryTests(unittest.TestCase):
    def test_roll_penalty_is_independent_of_heading(self):
        from research_a.models.rollout import expmap
        from research_a.online.actions import JointTargets
        from research_a.online.dynamics import FlatGeometry
        from research_a.online.env import flat_model
        from research_a.online.tgi_flat import FlatReward

        model = flat_model()
        joints = JointTargets(model, "cpu")
        fn = FlatReward(FlatGeometry(model, "cpu"), joints)
        yaw = expmap(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, torch.pi / 2]]))
        roll = expmap(torch.tensor([[torch.pi / 12, 0.0, 0.0]]))
        q = joints.default.expand(2, -1)
        p = torch.tensor([[0.0, 0.0, 0.78]]).expand(2, -1)
        z = torch.zeros(2, 3)
        score = fn(
            (p, yaw @ roll, q, z, z, torch.zeros_like(q)), z, torch.ones(2, 2), q, q
        )
        torch.testing.assert_close(score[0], score[1])

    def test_sole_jacobian_and_reward_gradient(self):
        import mujoco
        import numpy as np

        from research_a.models.rollout import unpack
        from research_a.online.actions import JointTargets
        from research_a.online.dynamics import FlatGeometry
        from research_a.online.env import flat_model
        from research_a.online.tgi_flat import FlatReward
        from research_a.robots.g1 import FEET_NAMES

        model = flat_model()
        data = mujoco.MjData(model)
        joints = JointTargets(model, "cpu")
        geo = FlatGeometry(model, "cpu")
        fn = FlatReward(geo, joints)
        rng = np.random.default_rng(13)
        data.qpos[:] = model.key("init_state").qpos
        data.qvel[:] = rng.normal(size=model.nv)
        mujoco.mj_integratePos(model, data.qpos, data.qvel, 0.07)
        mujoco.mj_forward(model, data)
        raw = torch.tensor(
            np.r_[data.qpos, data.qvel], dtype=torch.float32, requires_grad=True
        )
        state = unpack(raw[None])
        vel, gap = fn.feet(state)
        feet, _ = geo.feet(state)
        torch.testing.assert_close(gap.mean(-1), feet[:, :, 2])
        for i, name in enumerate(FEET_NAMES):
            jac = np.zeros((3, model.nv))
            point = feet[0, i].detach().numpy().astype(float)
            mujoco.mj_jac(model, data, jac, None, point, model.site(name).bodyid[0])
            np.testing.assert_allclose(
                vel[0, i].detach().numpy(), (jac @ data.qvel)[:2], atol=1e-5
            )
        logits = torch.zeros(1, 2, requires_grad=True)
        score = fn(
            state,
            torch.tensor([[0.5, 0.0, 0.0]]),
            logits.sigmoid(),
            joints.default[None],
            joints.default[None],
        )
        score.sum().backward()
        for grad in (raw.grad, logits.grad):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.norm(), 0)
