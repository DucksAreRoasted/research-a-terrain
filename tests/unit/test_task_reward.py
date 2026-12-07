import unittest
from importlib.util import find_spec

from experiments.actor.audit_reward import terminal_score


class TerminalTest(unittest.TestCase):
    def test_partial_and_aligned(self):
        self.assertEqual(terminal_score(4, 4, False, True), 0.6)
        self.assertEqual(terminal_score(3, 5, True, True), 0.6)
        self.assertEqual(terminal_score(4, 4, False, False), 1)


@unittest.skipUnless(find_spec("torch"), "Install training dependencies")
class RewardTest(unittest.TestCase):
    def test_void_and_jump(self):
        import torch

        from experiments.actor.task_reward import quality

        z = torch.zeros(3, 30)
        valid = torch.ones_like(z, dtype=torch.bool)
        valid[1, 7] = False
        z[2, 15:] = 0.041
        torch.testing.assert_close(
            quality(z, valid), torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
        )

    def test_event_time_and_gradient(self):
        import torch

        from experiments.actor.task_reward import RADIUS, costs

        field = torch.linspace(0, 1, 25).expand(2, 2, 25, 25).clone()
        b = dict(field=field, xy=torch.zeros(2, 2), frac=torch.tensor([0.0, 0.25]))
        old = torch.zeros(1, 2, 2, requires_grad=True)
        new = torch.tensor([[[RADIUS, 0.0], [0.0, 0.0]]], requires_grad=True)
        event = torch.tensor([[1, 0]])
        risk = costs(b, event, old, new)
        torch.testing.assert_close(risk, torch.full_like(risk, 0.375))
        risk.sum().backward()
        self.assertAlmostEqual(new.grad[0, 0, 0].item(), -0.25 / RADIUS, places=5)
        self.assertEqual(
            float(old.grad[0, 1].abs().sum() + new.grad[0, 1].abs().sum()), 0
        )
        self.assertEqual(
            float(costs(b, event * 0, old.detach(), new.detach()).sum()), 0
        )

    def test_progress_and_failure(self):
        import torch

        from experiments.actor.task_reward import task_step
        from research_a.models.rollout import unpack

        x = torch.zeros(3, 71)
        x[:, 2] = 0.75
        x[:, 3] = 1.0
        y = x.clone()
        y[:, 0] = torch.tensor([0.011, 0.014, 0.014])
        y[2, 2] = 0.45
        r, done = task_step(
            unpack(x), unpack(y), torch.zeros(3, dtype=torch.bool), torch.zeros(3, 2)
        )
        self.assertGreater(r[1], r[0])
        self.assertEqual(float(r[2]), -2.0)
        self.assertTrue(done[2])
