import torch

from research_a.online.replay_adjoint import slow_windows


def test_only_active_slow_forward_windows_are_selected():
    raw = torch.zeros(160, 3, 71)
    raw[:, :, 3] = 1.0
    cmd = torch.zeros(160, 3, 3)
    cmd[:, :2, 0] = 0.45
    cmd[:, 2, 0] = -0.45
    raw[:, 0, 36] = 0.45
    active = torch.ones(160, 3, dtype=torch.bool)
    active[100:] = False
    t, j = slow_windows(
        {
            "active": active,
            "raw": raw,
            "nxt": raw,
            "cmd": cmd,
            "origins": torch.zeros(3, 3),
        }
    )
    assert len(t) == 2
    assert (j == 1).all() and (t % 5 == 0).all()
    assert (t + 30 <= 100).all() and (t[0] - t[1]).abs() >= 40
