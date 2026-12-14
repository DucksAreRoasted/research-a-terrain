from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.online.tri_probe import offsets
from scripts.online.tri_stone_forks import lateral
from scripts.online.tri_stone_report import policy


def test_roll_and_baselines():
    names = [
        f"{side}_{joint}_joint"
        for side in ["left", "right"]
        for joint in ["hip_pitch", "knee", "ankle_pitch", "hip_roll", "ankle_roll"]
    ]
    joints = SimpleNamespace(names=names)
    x = lateral(joints, 3, "cpu", True).reshape(32, 12, 3, 29)
    y = offsets(joints, 3, "cpu").reshape(32, 6, 3, 29)
    torch.testing.assert_close(x[:, :5], y[:, :5])
    torch.testing.assert_close(x[:, -1], y[:, -1])
    assert x[12:].count_nonzero() == 0
    torch.testing.assert_close(x[:, 5:11, :, 8], -x[:, 5:11, :, 9])
    torch.testing.assert_close(x[:, 9], -x[:, 10])
    assert 0.39 < float(x[:, 9, :, 8].max() / 4) < 0.4


def test_best_passing_branch_and_no_sham():
    d = pd.DataFrame(
        {
            "action": ["none", "sham", "roll+40"],
            "stop": [350, 1050, 330],
            "passed": [False, True, True],
            "wm": [0, 9, -1],
            "x4": [0, 9, 1],
        }
    )
    rows = list(policy(d.assign(start=205, trial=0, alive260=True, alive300=True)))
    assert [a["passed"] for a in rows] == [0, 1, 1]
    np.testing.assert_array_equal([a["max_stop"] for a in rows], [350, 330, 330])
