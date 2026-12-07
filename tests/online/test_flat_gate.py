"""Do not advance a stable but command-independent policy to terrain."""

import unittest
from importlib.util import find_spec

if find_spec("mjlab") and find_spec("torch"):
    from scripts.online.evaluate_flat import flat_gate


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class FlatGateTests(unittest.TestCase):
    def rows(self, stop, go):
        return [
            {
                "mode": mode,
                "speed": speed,
                "vx": v,
                "velocity_error": abs(speed - v),
                "falls": 0,
            }
            for mode, speed, v in [
                ("zero", 0.2, -0.1),
                ("initial", 0.2, -0.2),
                ("ema", 0.0, stop),
                ("ema", 0.2, go),
            ]
        ]

    def test_constant_drift_cannot_pass(self):
        for v in (0, 0.01, 0.1, 0.2, 0.3):
            self.assertFalse(flat_gate(self.rows(v, v)))

    def test_response_and_stability(self):
        rows = self.rows(0.01, 0.18)
        self.assertTrue(flat_gate(rows[::-1]))
        rows[-2]["falls"] = 2
        self.assertFalse(flat_gate(rows))

    def test_lateral_error_counts(self):
        rows = self.rows(0.01, 0.18)
        rows[-1]["velocity_error"] = 0.195
        self.assertFalse(flat_gate(rows))

    def test_diagnostic_modes_do_not_replace_ema(self):
        rows = self.rows(0.1, 0.1)
        rows.extend({**row, "mode": "feedback"} for row in self.rows(0, 0.2)[-2:])
        self.assertFalse(flat_gate(rows))

    def test_probe_uses_only_current_frame_for_feedback(self):
        import torch

        from research_a.online.collector import ColdActor
        from scripts.online.check_balance import BalanceProbe

        actor = ColdActor()
        history = torch.zeros(2, 5, 96)
        history[0, 0, 3] = 5
        history[1, -1, 3] = 0.25
        params = torch.zeros(14)
        params[8] = 2
        probe = BalanceProbe(actor, params, 0)
        result = probe.mean(history, torch.ones(2, 5), torch.zeros(2, 3))
        expected = torch.zeros_like(result)
        expected[1, [4, 10]] = 0.5
        torch.testing.assert_close(result, expected)
