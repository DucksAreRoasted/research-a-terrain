import numpy as np
import torch

from scripts.online.probe_m5_stair_retreat import pulse, score_unprompted


def test_retreat_and_reapproach():
    a = torch.tensor([-1, 10, 60, 70, 95, 105])
    torch.testing.assert_close(
        pulse(a, torch.full((6,), 0.45)),
        torch.tensor([0.45, -0.3, -0.3, 0.0, 0.0, 0.45]),
    )


def test_passive_recoil_is_not_a_step():
    frames = np.zeros((40, 3, 53))
    frames[:, :, 36] = 0.45
    frames[5:21, :, 0] = -0.12
    frames[21:, :, 0] = 0.21
    frames[15:, 1:, 39] = 150
    frames[15:, 1:, 51] = -0.12
    frames[21:, 2, 42] = 200
    rows = [
        dict(
            trigger=0,
            end=39,
            level=1,
            edge_x=0.1,
            contact=0,
            stable=False,
            retry_support=False,
            retry_cross=False,
            recovered=False,
            retreat_m=None,
        )
        for _ in range(3)
    ]
    result = score_unprompted(frames, rows)
    assert result["retreat"] == 2 and result["recross"] == 1
    assert not rows[0]["short_retreat"] and not rows[1]["recross"]
