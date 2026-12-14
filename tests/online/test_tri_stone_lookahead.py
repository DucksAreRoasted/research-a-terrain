import numpy as np
import pytest

from scripts.online.tri_stone_lookahead_report import responses


def test_precontact_cutoff_and_unknown():
    a = {"scan": np.zeros((3, 2, 102)), "target": np.zeros((3, 2, 29))}
    b = {k: v.copy() for k, v in a.items()}
    b["scan"][1, :, -1] = 2
    b["target"][1, :, 0] = 0.005
    b["target"][2, :, 0] = 0.02
    d = responses(a, b, np.array([20, 22]))
    assert np.isinf(d.grid_ms[0]) and d.grid_ms[1] == 20
    assert np.isinf(d.action_ms[0]) and d.action_ms[1] == 20
    assert np.isinf(d.large_ms).all()
    assert d.frames.tolist() == [0, 1]
    b["scan"][0, 0, 51] = 0.01
    with pytest.raises(AssertionError):
        responses(a, b, np.array([20, 22]))
