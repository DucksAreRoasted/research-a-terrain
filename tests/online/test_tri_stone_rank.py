import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_stone_rank_report import LABELS, analyze, concordance, projected


def test_equal_weight_per_informative_start():
    x = np.array([[1, 2, 3], [1, 1, 1], [2, 0, 1]])
    y = np.array([[1, 2, 3], [0, 1, 1], [1, 1, 1]])
    assert concordance(x, y) == (2, 5, 0.75)
    assert concordance(-x, y) == (2, 5, 0.25)
    assert np.isnan(concordance(x, y * 0)[2])


def test_sham_excluded_from_candidates():
    d = pd.DataFrame(
        {
            "fork": 200,
            "seed": 1,
            "start": 0,
            "action": range(6),
            "wm": [0, 3, 2, 1, 0, 0],
        }
    )
    d["projection"] = d["physical"] = d.wm
    for key in LABELS:
        d[key] = d.action == 5
    r = analyze(d).query("label=='reach4'").iloc[0]
    assert r["repeat"] == 1 and r.oracle == 0 and r.informative == 0
    with pytest.raises(ValueError):
        analyze(d.iloc[:-1])


def test_projection_needs_two_consecutive_frames_and_no_failure():
    z = {
        "top": np.tile([[-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]], (1, 15, 1, 1)),
        "origin": np.zeros((1, 3)),
        "wm_feet": np.zeros((3, 1, 2, 3)),
        "wm_contact": np.ones((3, 1, 2)),
        "wm_failed": np.zeros((3, 1), bool),
    }
    assert projected(z, 0)[0] > 0.99
    z["wm_failed"][1] = True
    assert projected(z, 0)[0] == 0
    z["wm_failed"][:] = False
    z["wm_feet"][1, :, :, 0] = 2
    assert projected(z, 0)[0] < 1e-6
