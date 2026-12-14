import numpy as np
import pandas as pd
import pytest
import torch

from scripts.online.tri_stone_rescue import layout, pulses
from scripts.online.tri_stone_rescue_report import (
    LABELS,
    matrices,
    risk,
    roll,
    summarize,
)


def test_residual_symmetry_and_tail():
    class Joints:
        names = tuple(
            f"{leg}_{joint}_{axis}_joint"
            for leg in ("left", "right")
            for joint in ("hip", "ankle")
            for axis in ("roll", "pitch")
        )

    u = pulses(Joints, torch.zeros(1), 1)
    for i in [1, 3, 5]:
        torch.testing.assert_close((u[:, i] + u[:, i + 1]) / 2, u[:, 0])
    assert torch.count_nonzero(u[17:]) == 0 and torch.count_nonzero(u[2:, 0]) == 0
    assert u[8, 2, Joints.names.index("right_hip_roll_joint")].item() == pytest.approx(
        -0.48
    )


def test_same_action_success_required_in_both_repeats():
    start, action, rep = layout(4211)
    d = pd.DataFrame(
        {
            "seed": 4211,
            "side": 1,
            "start": start,
            "action": action,
            "rep": rep,
            "eligible": start > 0,
            "wm": action,
            "cover": -action,
        }
    )
    d[LABELS] = False
    d["joint"] = (action == rep) | (action == 6) & (start == 1)
    for k in ["margin", "roll", "touch_roll", "touch_vy", "vy", "right_y"]:
        d[k] = 0.0
    table, _ = summarize(d)
    r = table.query("label=='joint' and rule=='wm'").iloc[0]
    assert (r.n, r.attainable, r.success, r.gain) == (63, 1, 1, 1)
    with pytest.raises(ValueError):
        matrices(d.iloc[1:])
    d.loc[1, "eligible"] = False
    with pytest.raises(ValueError):
        matrices(d)


def test_roll_wxyz_and_group_exclusion():
    state = np.zeros((2, 7))
    state[:, 3] = np.cos(0.1)
    state[:, 4] = np.sin([0.1, -0.1])
    np.testing.assert_allclose(roll(state), [0.2, -0.2])
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "start": np.arange(128) % 64,
            "side": 1,
            "seed": np.repeat([4211, 4311], 64),
            "any_joint": np.arange(128) % 2,
        }
    )
    for k in ["margin", "roll", "touch_roll", "touch_vy", "vy", "right_y"]:
        x[k] = rng.normal(size=128)
    a, first = risk(x)
    assert a.query("features=='side_only'").auc.eq(0.5).all()
    x.loc[x.start % 8 < 2, "any_joint"] = 1
    _, second = risk(x)
    np.testing.assert_allclose(
        first.loc[first.fold == 0, "fork"], second.loc[second.fold == 0, "fork"]
    )
