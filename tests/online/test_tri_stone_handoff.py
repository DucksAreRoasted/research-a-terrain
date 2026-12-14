import numpy as np
import pandas as pd
import pytest
import torch

from scripts.online.tri_stone_handoff import layout, mix
from scripts.online.tri_stone_handoff_report import OUTCOMES, contrasts, stable


def test_first_live_tick_independent_from_pulse_end():
    r = torch.tensor([0, 12, 12, 32, 32])
    p = torch.tensor([28, 12, 28, 12, 28])
    base = torch.ones((5, 1))
    for tick, expected in [
        (11, [6, 3, 3, 3, 3]),
        (12, [6, 4, 6, 1, 3]),
        (28, [4, 4, 4, 1, 1]),
        (32, [4] * 5),
    ]:
        actual = mix(tick, 4 * base, base, 2 * base, r, p)
        np.testing.assert_array_equal(actual[:, 0].numpy(), expected)


def test_full_pairing_and_stable_gains():
    start, rep, r, p = layout(4011)
    d = pd.DataFrame(
        {"seed": 4011, "side": 1, "start": start, "rep": rep, "release": r, "stop": p}
    )
    d[OUTCOMES] = False
    d["third"] = (r == 0) & ((start == 0) | (rep == 1)) | ((r == 32) & (start < 3))
    s = stable(d)
    a = (
        contrasts(s)
        .query("kind=='feedback' and p0==28 and r1==0 and outcome=='third'")
        .iloc[0]
    )
    assert (a.before, a.after, a.gain, a.loss, a.net) == (3, 1, 0, 2, -2)
    assert s.query("release==0 and stop==28").repeats_disagree_third.sum() == 63
    with pytest.raises(ValueError, match="Incomplete"):
        stable(d.iloc[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        stable(pd.concat([d, d.iloc[:1]]))


def test_directional_response_matches_same_start_and_repeat():
    from scripts.online.tri_stone_handoff_report import response

    d = pd.DataFrame(
        [
            {
                "start": 2,
                "seed": 1,
                "release": 12,
                "stop": stop,
                "side": side,
                "rep": rep,
                "left_y20": 4 + rep + side * stop * 0.001,
                "roll20": 0.5 + side * stop * 0.002,
            }
            for side in (-1, 1)
            for stop in (0, 28)
            for rep in (0, 1)
        ]
    )
    v = response(d.sample(frac=1, random_state=38))
    np.testing.assert_allclose(v.left_y20, 0.028)
    np.testing.assert_allclose(v.roll20, 0.056)
    with pytest.raises(ValueError, match="missing"):
        response(d.iloc[:-1])


def test_rescue_count_is_not_a_third_row_gain():
    from scripts.online.tri_stone_handoff_report import support_transitions

    start, rep, r, p = layout(4011)
    d = pd.DataFrame(
        {"seed": 4011, "side": -1, "start": start, "rep": rep, "release": r, "stop": p}
    )
    d[OUTCOMES] = False
    d["left32"] = (p == 28) | (start >= 5)
    d["third"] = (start >= 5) & (p == 0)
    t = support_transitions(stable(d))
    assert t.loc[(12, -1, "rescued"), "n"] == 5
    assert t.loc[(12, -1, "rescued"), "won_third"] == 0
    assert t.loc[(12, -1, "both"), "lost_third"] == 59
