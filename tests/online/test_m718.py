import math

import torch

from research_a.online.recovery_student import PulseController, RecoveryStudent


def test_delayed_pulse_holds_original_leg_and_refractory_interval():
    pulses = torch.zeros(2, 9, 29)
    pulses[0, 1, 0] = 1.0
    pulses[1, 1, 0] = -1.0
    ctl = PulseController(None, pulses, 3, 0.5)
    active = torch.tensor([True, True, False])
    act = torch.zeros(3, 29)
    scores = torch.zeros(3, 9)
    scores[:, 1] = torch.tensor([1.0, 0.5, 1.0])
    for tick in range(55):
        args = (
            {"scores": scores, "leg": torch.full((3,), int(tick > 0))}
            if tick % 5 == 0
            else {}
        )
        a = ctl.step(tick, act, active, **args)
        expected = math.sin((tick - 7) * math.pi / 9) if 8 <= tick < 16 else 0.0
        torch.testing.assert_close(a[:, 0], torch.tensor([expected, 0.0, 0.0]))
    assert ctl.count.tolist() == [2, 0, 0]
    assert ctl.pending[0, 0] == -1


def test_scorer_has_no_cross_lane_feedback():
    m = RecoveryStudent().eval()
    x = torch.randn(4, 377)
    y = m(x)
    x[1:] = 0
    torch.testing.assert_close(y[0], m(x)[0])
    assert y.shape == (4, 9)
