"""Checks actor/critic derivatives, bilateral transforms and terminal bootstrap."""

import unittest
from importlib.util import find_spec

if find_spec("mjlab") and find_spec("torch"):
    import torch

    from research_a.models.one_step import DynamicsMLP
    from research_a.models.rollout import unpack
    from research_a.online.actions import JointTargets
    from research_a.online.collector import ColdActor, proprioception
    from research_a.online.dynamics import FlatGeometry
    from research_a.online.env import flat_model
    from research_a.online.policy import (
        Policy,
        balance_cost,
        flat_returns,
        frame,
        guarded_backward,
        imagine,
        paired_speed_cost,
        physical_targets,
    )
    from research_a.online.replay import OnlineReplay


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(321)
        m = flat_model()
        self.joints = JointTargets(m, "cpu")
        self.geo = FlatGeometry(m, "cpu")
        self.policy = Policy(ColdActor(), self.joints)
        self.state = torch.zeros(5, 71)
        self.state[:, :36] = torch.tensor(m.key("init_state").qpos)
        self.state[:, 36:] = torch.randn(5, 35) * 0.1

    def test_linear_control_and_twenty_critic_steps(self):
        from unittest.mock import patch

        actor = ColdActor(linear_actions=True)
        p = Policy(actor, self.joints)
        p.critic_epochs = 5
        restored = Policy(ColdActor(linear_actions=True), self.joints)
        restored.load_state_dict(p.state_dict())
        self.assertEqual(restored.critic_epochs, 5)
        raw = torch.full((5, 29), 2.0, requires_grad=True)
        targets = self.joints.targets(actor.transform(raw))
        self.assertTrue(((targets - self.joints.default) > 0.25).any())
        self.assertTrue((targets <= self.joints.upper).all())
        targets.sum().backward()
        self.assertAlmostEqual(raw.grad[0, 0].item(), 0.25)
        net = DynamicsMLP((32, 32))
        net.y_scale.fill_(0.005)
        b = {
            "state": self.state[:, None],
            "previous": self.joints.default.expand(5, 1, 29),
            "history": torch.randn(5, 5, 96),
            "history_mask": torch.ones(5, 5, dtype=torch.bool),
        }
        with patch(
            "research_a.online.policy.physical_targets", return_value=(None, [])
        ):
            row = p.update(net, self.geo, b, torch.zeros(5, 3), None)
        self.assertEqual(row["critic_steps"], 20)
        self.assertEqual(p.updates, 1)
        state = next(iter(p.critic_opts[1].state.values()))
        self.assertEqual(state["step"].item(), 20)

    def test_imagined_critic_bypasses_physical_label_gate(self):
        from unittest.mock import patch

        policy = Policy(
            ColdActor(linear_actions=True), self.joints, imagined_critic=True
        )
        policy.critic_epochs = 5
        policy.bootstrap = 0.0
        model = DynamicsMLP((32, 32))
        model.y_scale.fill_(0.005)
        b = {
            "state": self.state[:, None],
            "previous": self.joints.default.expand(5, 1, 29),
            "history": torch.randn(5, 5, 96),
            "history_mask": torch.ones(5, 5, dtype=torch.bool),
        }
        with patch("research_a.online.policy.physical_targets") as physical:
            row = policy.update(model, self.geo, b, torch.zeros(5, 3), None)
        physical.assert_not_called()
        self.assertEqual(row["physical_weight"], 0.0)
        self.assertEqual(row["terminal_grad_scale"], 1.0)
        self.assertEqual(row["critic_steps"], 20)
        self.assertGreater(row["actor_grad"], 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_frames_and_involution(self):
        target = torch.randn(5, 29)
        x = frame(unpack(self.state), self.joints.default, target)
        torch.testing.assert_close(
            x, proprioception(self.state, self.joints.default, target)
        )
        m = self.policy.mirror
        h = torch.randn(5, 5, 96)
        torch.testing.assert_close(h, m.observations(m.observations(h)))
        torch.testing.assert_close(target, m.action(m.action(target)))
        torch.testing.assert_close(self.joints.default, m.action(self.joints.default))

    def test_terminal_derivatives(self):
        r = torch.ones(3, 2, requires_grad=True)
        alive = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
        values = torch.full((4, 2), 2.0, requires_grad=True)
        g, labels = flat_returns(r, alive, values)
        self.assertFalse(labels.requires_grad)
        torch.testing.assert_close(labels[1, 0], torch.tensor(1.0))
        g.sum().backward()
        self.assertEqual(r.grad[2, 0], 0)
        self.assertEqual(values.grad[-1, 0], 0)
        self.assertGreater(values.grad[-1, 1], 0)

    def test_opposing_terminal_gradient(self):
        for enable, expected in [(0.0, 1.0), (1.0, 0.5)]:
            p = torch.tensor(2.0, requires_grad=True)
            tail = -10 * (p - p.detach())
            scale = guarded_backward(p + enable * tail, tail, [p], enable)
            self.assertAlmostEqual(p.grad.item(), expected)
            self.assertAlmostEqual(scale, 0.05 * enable)

    def test_calibration_split_and_censoring(self):
        pool = OnlineReplay(5, "cpu", capacity=12)
        state = self.state.clone()
        state[:, 36:] = 0
        for t in range(2):
            pool.append(
                state=state,
                next_state=state,
                episode=torch.zeros(5, dtype=torch.long),
                step=torch.full((5,), t),
                frame=torch.zeros(5, 96),
                fallen=torch.tensor([True, True, True, False, False]) & bool(t),
                timeout=torch.tensor([False, False, False, True, False]) & bool(t),
                command=torch.zeros(5, 3),
                target=torch.zeros(5, 29),
                previous=torch.zeros(5, 29),
            )
        starts = pool.read(
            torch.zeros(5, dtype=torch.long), torch.arange(5), starts_only=True
        )
        x, y = physical_targets(pool, starts, calibration=True)
        _, test_y = physical_targets(pool, starts, monitor=True)
        self.assertEqual(x.shape, (1, 488))
        self.assertEqual(len(test_y), 2)
        torch.testing.assert_close(y, torch.tensor([1.75 + 0.99 * (1.75 - 2)]))
        torch.testing.assert_close(test_y, y.expand(2))

    def test_balance_translation_and_command(self):
        state = self.state.clone()
        state[:, 36:39] = 0
        command = torch.zeros(5, 3)
        original = balance_cost(unpack(state), command, self.geo)
        state[:, :2] += 1.5
        state[:, 36] = command[:, 0] = 0.2
        torch.testing.assert_close(
            balance_cost(unpack(state), command, self.geo), original
        )

    def test_absolute_pair_rejects_backward_shift(self):
        slow = torch.tensor([0.0, -0.2], requires_grad=True)
        fast = torch.tensor([0.2, 0.0], requires_grad=True)
        relative = paired_speed_cost(slow, fast, 0.2, absolute=False)
        torch.testing.assert_close(relative, torch.zeros(2))
        cost = paired_speed_cost(slow, fast, 0.2, absolute=True)
        torch.testing.assert_close(cost, torch.tensor([0.0, 4.0]))
        cost.sum().backward()
        self.assertLess(slow.grad[1], 0)
        self.assertLess(fast.grad[1], 0)

    def test_paired_rollout_has_common_noise_and_separate_commands(self):
        p = self.policy
        net = DynamicsMLP((32, 32))
        net.y_scale.fill_(0.005)
        # A command-blind actor must generate the same history in both branches.
        with torch.no_grad():
            p.actor.net[0].weight[:, -3:] = 0
        b = {
            "state": self.state[:, None],
            "previous": self.joints.default.expand(5, 1, 29),
            "history": torch.randn(5, 5, 96),
            "history_mask": torch.ones(5, 5, dtype=torch.bool),
        }
        loss, x, y, *_ = imagine(
            p.actor,
            p.critic,
            net,
            self.geo,
            self.joints,
            p.mirror,
            b,
            torch.zeros(5, 3),
            0.0,
            balance_weight=3,
            paired_weight=2,
        )
        torch.testing.assert_close(x[:, :5, :-3], x[:, 5:, :-3])
        self.assertTrue((x[:, :5, -3] == 0).all())
        self.assertTrue((x[:, 5:, -3] == 0.2).all())
        self.assertEqual(y.shape, (8, 10))
        loss.backward()
        self.assertTrue(torch.isfinite(p.actor.net[0].weight.grad).all())
        self.assertTrue(all(v.grad is None for v in net.parameters()))

    def test_gradient_isolation(self):
        p = self.policy
        net = DynamicsMLP((32, 32))
        net.y_scale.fill_(0.005)
        b = {
            "state": self.state[:, None],
            "previous": self.joints.default.expand(5, 1, 29),
            "history": torch.randn(5, 5, 96),
            "history_mask": torch.ones(5, 5, dtype=torch.bool),
        }
        command = torch.zeros(5, 3)
        p.horizon = 32
        restored = Policy(ColdActor(), self.joints)
        restored.load_state_dict(p.state_dict())
        self.assertEqual(restored.horizon, 32)
        loss, x, y, _, _, _ = imagine(
            p.actor,
            p.critic,
            net,
            self.geo,
            self.joints,
            p.mirror,
            b,
            command,
            1.0,
            horizon=restored.horizon,
        )
        self.assertEqual(y.shape, (32, 5))
        self.assertFalse(x.requires_grad or y.requires_grad)
        loss.backward()
        self.assertTrue(
            all(v.grad is None and v.requires_grad for v in net.parameters())
        )
        self.assertTrue(all(v.grad is None for v in p.critic.parameters()))
        grad = [v.grad.clone() for v in p.actor.parameters()]
        self.assertGreater(sum(g.norm() for g in grad), 0)
        (p.critic(x).squeeze(-1) - y).square().mean().backward()
        for v, g in zip(p.actor.parameters(), grad, strict=True):
            torch.testing.assert_close(v.grad, g)
