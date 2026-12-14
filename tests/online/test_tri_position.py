import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_position import distances, matched, spread
from scripts.online.tri_value_phase import onset


def test_valid_front_and_first_hit():
    z = np.array([[[0.0, 0, 0.1], [0, 0.05, 0.05]]])
    valid = np.ones_like(z, bool)
    dx = np.array([0, 0.01, 0.02])
    assert distances(z, valid, dx, 0.04)[0] == pytest.approx(0.005)
    valid[0, 1, 0] = False
    assert distances(z, valid, dx, 0.04)[0] == pytest.approx(0.015)
    assert np.isinf(distances(z, valid, dx, 0.2)[0])


def test_loaded_switch_and_termination():
    a = np.zeros((10, 1, 2), bool)
    a[1:, 0, 1] = True
    a[7:, 0, 0] = True
    done = np.zeros((10, 1), bool)
    assert onset(a, done, 1)[0] == 1
    assert onset(a, done, 3)[0] == 7
    done[6] = True
    assert onset(a, done, 3)[0] == 10
    t = np.zeros((16, 2, 2))
    t[12, 1] = 0.02
    t[13:, 1] = 5.0
    assert spread(t, [1], [0], np.arange(16)[:, None] < 13)[0] == pytest.approx(20)


def test_route_matching_discards_unpaired():
    x = pd.DataFrame(
        {
            "split": "A",
            "kind": "stairs",
            "row": 1,
            "trial": [0, 0, 0, 1],
            "tick": [1, 2, 3, 1],
            "physics": [1.0, 2.0, 4.0, 100.0],
            "gain": 0.0,
            "covered": True,
            "front4": [0.1, 0.5, 0.6, 0.1],
        }
    )
    x["front2"] = x["front6"] = x.front4
    for k in [
        "base_step",
        "picked_step",
        "base_air3",
        "physical_mrad",
        "model_mrad",
        "delta",
    ]:
        x[k] = 0.0
    r = next(a for a in matched(x) if a["field"] == "physics")
    assert r["pairs"] == 1 and r["mean"] == -2
