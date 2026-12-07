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
    from research_a.online.policy import Policy, flat_returns, frame, imagine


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
        loss, x, y, _, _ = imagine(
            p.actor, p.critic, net, self.geo, self.joints, p.mirror, b, command, 1.0
        )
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
