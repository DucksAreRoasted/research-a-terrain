import numpy as np
import pytest
import torch

from scripts.online.tri_bias import compare
from scripts.online.tri_factor import MODES, cross
from scripts.online.tri_instant import effects


def test_cross_isolates_coordinates_and_windows():
    x = torch.arange(6 * 4 * 102, dtype=torch.float32).reshape(-1, 102)
    fixed = torch.full((2, 4, 2, 51), -1.0)
    nominal = torch.tensor([[0.0, 0.1], [0.0, -0.1]])
    fixed[..., :2] = nominal
    original = x.clone()
    y = cross(x, fixed, nominal, torch.tensor([True, False, True, True])).view(
        6, 4, 2, 51
    )
    assert MODES == ("normal", "repeat", "coord", "query", "nominal", "swap")
    assert torch.equal(x, original)
    raw = original.view_as(y)
    assert torch.equal(y[:2], raw[:2])
    assert (y[2, :, :, :2] == nominal).all()
    assert torch.equal(y[2, :, :, 2:], raw[2, :, :, 2:])
    assert torch.equal(y[3, :, :, :2], raw[3, :, :, :2])
    assert torch.equal(y[3, :, :, 2:], fixed[0, :, :, 2:])
    assert torch.equal(y[4], fixed[1])
    assert torch.equal(y[5, :, :, :2], raw[5, [3, 1, 0, 2], :, :2])
    assert torch.equal(y[5, :, :, 2:], raw[5, :, :, 2:])


def test_effects_sum_and_interaction():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_route_report import factor_effects

    x = pd.DataFrame(
        {
            "normal": [1, 1, 1],
            "coord": [0, 1, 0],
            "query": [1, 0, 0],
            "nominal": [0, 0, 0],
        }
    )
    f = factor_effects(x)
    np.testing.assert_allclose(f.coordinate + f.window, x.normal - x.nominal)
    np.testing.assert_allclose(f.coordinate, [1, 0, 0.5])
    np.testing.assert_allclose(f.window, [0, 1, 0.5])
    np.testing.assert_allclose(
        f.interaction, effects(x.normal, x.coord, x["query"], x.nominal)["interaction"]
    )


def test_branch_keeps_winner_and_discounts_failure():
    n = 4
    blank = np.zeros((32, 6 * n))
    fail = blank.astype(bool)
    fail[0, n : 2 * n] = True
    target = np.zeros((32, 6 * n, 29))
    foot = np.zeros((32, 6 * n, 2, 3))
    z = {
        "reward": blank.copy(),
        "failed": fail,
        "wm_target": target,
        "target": target,
        "feet": foot,
    }
    z["reward"][0, n : 2 * n] = [1, 2, 3, 4]
    z["reward"][1, n : 2 * n] = 20
    z["reward"][0, 2 * n : 3 * n] = 7
    a = {
        "reward": blank.copy(),
        "corrected": blank.copy(),
        "failed": fail,
        "feet": foot,
        **dict.fromkeys(
            [
                "support",
                "hiking_edge",
                "slip",
                "action_change",
                "posture_and_other_motion",
            ],
            blank,
        ),
    }
    a["reward"][0, n : 2 * n] = 5
    b = {**a, "reward": a["reward"] * 0.8, "corrected": a["reward"] * 0.6}
    y = compare(z, a, b, n, groups=np.array([1, 1, 2, 2]))
    np.testing.assert_allclose(y["choice"], 1)
    np.testing.assert_allclose(y["physics"], [1, 2, 3, 4])
    np.testing.assert_allclose(y["oracle"], 7)
    np.testing.assert_allclose(y["matched"], [3.5, 3.5, 1.5, 1.5])
    np.testing.assert_allclose(y["policy32"] + y["contact32"] + y["rest32"], y["bias"])
