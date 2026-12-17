import unittest

import torch

from research_a.online.contact_objective import joint_terms
from research_a.online.dynamics import ContactDynamics, FlatGeometry, objective
from research_a.online.env import flat_model
from research_a.robots.g1 import CONTROL_DT


class JointContactTests(unittest.TestCase):
    def test_pair_and_end_mask(self):
        force = torch.ones(1, 8, 2, 3)
        impulse = torch.cat((force, -force), -1) * CONTROL_DT
        strike = torch.zeros(1, 8, 2, dtype=torch.bool)
        err = torch.zeros(1, 8, 70)
        strike[0, -1, 0] = True
        impulse[0, -1, 0, 2] += 1
        self.assertEqual(
            sum(joint_terms(force, -force, err, impulse, strike).values()).item(), 0
        )
        strike[0, -2, 0] = True
        self.assertGreater(
            joint_terms(force, -force, err, impulse, strike)["impulse_loss"].item(), 0
        )
        impulse[0, -1, 0, 2] -= 1
        impulse[0, -2, 0, 3] += 0.2
        impulse[0, -1, 0, 3] -= 0.2
        self.assertGreater(
            joint_terms(force, -force, err, impulse, strike)["moment_loss"].item(), 0
        )

    def test_relative_velocity_and_mask(self):
        force = torch.zeros(1, 8, 2, 3)
        impulse = torch.zeros(1, 8, 2, 6)
        strike = torch.zeros(1, 8, 2, dtype=torch.bool)
        strike[0, 1, 1] = True
        err = torch.zeros(1, 8, 70)

        def measure():
            return joint_terms(force, force, err, impulse, strike)[
                "relative_loss"
            ].item()

        err[0, 3, 41] = 1
        err[0, 2, 41] = err[0, 2, 47] = 1
        self.assertEqual(measure(), 0.0)
        err[0, 2, 47] = -1
        self.assertGreater(measure(), 0.0)

    def test_opt_in_preserves_forward_and_backpropagates(self):
        model = ContactDynamics((32, 32))
        geo = FlatGeometry(flat_model(), "cpu")
        state = torch.zeros(2, 9, 71)
        state[:, :, 2] = 0.8
        state[:, :, 3] = 1
        batch = {
            "state": state,
            "target": torch.zeros(2, 8, 29),
            "previous": torch.zeros(2, 8, 29),
            "next_contact": torch.ones(2, 8, 2),
            "foot_force": torch.ones(2, 8, 2, 3),
        }
        original = objective(model, geo, batch, error_target="successor")
        batch.update(
            impulse=torch.ones(2, 8, 2, 6), strike=torch.ones(2, 8, 2, dtype=torch.bool)
        )
        loss, _, _, pred, _ = objective(
            model, geo, batch, error_target="successor", contact_joint=True
        )
        torch.testing.assert_close(original[3], pred, rtol=0, atol=0)
        self.assertGreater(loss.item(), original[0].item())
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(model.net[-1].bias.grad[74:77].abs().sum().item(), 0)

    def test_ablation_masks_and_risk(self):
        force = torch.zeros(2, 8, 2, 3)
        impulse = torch.zeros(2, 8, 2, 6)
        strike = torch.zeros(2, 8, 2, dtype=torch.bool)
        strike[:, 0, 0] = True
        error = torch.zeros(2, 8, 70)
        error[0, 0, 41] = 0.3
        impulse[0, 0, 0, 1] = 0.5
        args = (force, force, error, impulse, strike)
        full = joint_terms(*args)
        self.assertEqual(set(joint_terms(*args, variant="relative")), {"relative_loss"})
        self.assertEqual(
            set(joint_terms(*args, variant="wrench")), {"impulse_loss", "moment_loss"}
        )
        risk = torch.zeros_like(strike)
        self.assertEqual(full, joint_terms(*args, variant="risk", risk=risk))
        risk[0, 0, 0] = True
        weighted = joint_terms(*args, variant="risk", risk=risk)
        for key in ("impulse_loss", "relative_loss", "response_loss"):
            torch.testing.assert_close(weighted[key], 1.5 * full[key])
        with self.assertRaises(ValueError):
            joint_terms(*args, variant="risk")

    def test_teacher_preserves_equal_trajectory(self):
        import copy

        model = ContactDynamics((32, 32))
        teacher = copy.deepcopy(model).requires_grad_(False)
        geo = FlatGeometry(flat_model(), "cpu")
        state = torch.zeros(2, 9, 71)
        state[:, :, 2] = 0.8
        state[:, :, 3] = 1
        batch = {
            "state": state,
            "target": torch.zeros(2, 8, 29),
            "previous": torch.zeros(2, 8, 29),
            "next_contact": torch.ones(2, 8, 2),
            "foot_force": torch.ones(2, 8, 2, 3),
            "impulse": torch.zeros(2, 8, 2, 6),
            "strike": torch.ones(2, 8, 2, dtype=torch.bool),
        }

        def measured():
            diagnostics = {}
            loss = objective(
                model,
                geo,
                batch,
                error_target="successor",
                contact_joint=True,
                teacher=teacher,
                diagnostics=diagnostics,
            )[0]
            return loss, diagnostics["retention_loss"]

        self.assertEqual(measured()[1], 0)
        with torch.no_grad():
            model.net[-1].bias[41] += 0.1
        loss, penalty = measured()
        self.assertGreater(penalty, 0)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
