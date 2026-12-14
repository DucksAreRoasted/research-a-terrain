import numpy as np
import pytest

from scripts.online.tri_stone_flip import layout, local_scene
from scripts.online.tri_stone_flip_report import reversal, validate


def test_repeat_must_reverse_in_same_direction_on_same_pair():
    x = np.zeros((2, 2, 4, 5), int)
    x[0, :, 0, 3] = 1
    x[1, :, 0, 4] = 1
    x[:, 0, 1] = x[:, 0, 0]
    x[:, 1, 1] = x[::-1, 1, 0]
    x[:, 0, 2] = x[:, 0, 0]
    x[0, 1, 2, 1] = 1
    x[1, 1, 2, 2] = 1
    stats, stable = reversal(x)
    assert stats["pairs_first"] == 3 and stats["pairs_repeat"] == 3
    assert stats["pairs_stable"] == stats["large_expected"] == 1
    assert stable[0, -1]


def test_geometry_and_duplicate_control_validation():
    def fixture(side):
        start, action, rep = layout()
        terrain = local_scene(side)
        return {
            "top": np.array(
                [[p.top for p in parts[2:152]] for parts, _ in terrain.tiles]
            ),
            "start": start,
            "action": action,
            "rep": rep,
            "side": side,
            "release": 32,
            "seed": 1,
            "state": start[:, None],
            "prev": start[:, None],
            "warm": start[:, None],
            "target": action[None, :, None].copy(),
        }

    a, b = fixture(-1), fixture(1)
    idx = validate(a, b)
    assert idx.shape == (2, 64, 5)
    b["target"][0, 0, 0] += 1
    with pytest.raises(AssertionError):
        validate(a, b)
    a["target"][0, 0, 0] += 1
    with pytest.raises(AssertionError):
        validate(a, b)
