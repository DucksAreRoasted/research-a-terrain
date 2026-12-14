import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_stone_rescue_horizon import covered, report, scores


def test_completion():
    assert covered(np.array([[-1, 300], [301, -1], [-1, -1]]), 32).tolist() == [
        True,
        False,
        False,
    ]


def test_censor():
    z = {
        "length": np.array([2]),
        "reward": np.ones((4, 1)),
        "start": np.array([0]),
        "top": np.zeros((1, 60, 4, 3)),
    }
    for m in ("wm", "forced"):
        z[m + "_reward"] = z["reward"]
        z[m + "_feet"] = np.zeros((4, 1, 2, 3))
        z[m + "_contact"] = np.ones((4, 1, 2))
        z[m + "_failed"] = np.zeros((4, 1), bool)
    s = scores(z, 4)
    assert s["forced"][0] == s["physics"][0] == 1.99
    assert s["wm"][0] > s["forced"][0]
    assert s["wm_cover"][0] == 0.5 and s["forced_cover"][0] == 0
    z["forced_failed"][0] = True
    assert scores(z, 4)["forced"][0] == 1


def test_incomplete():
    with pytest.raises(ValueError, match="Incomplete"):
        report(
            pd.DataFrame([{"seed": 1, "side": 1, "start": 0, "rep": 0, "action": 0}])
        )
