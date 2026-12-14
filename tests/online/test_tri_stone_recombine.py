import numpy as np
import pytest

from scripts.online.tri_stone_recombine_report import (
    direction,
    geometry,
    predict,
    regress,
)


def test_direction_excludes_sham_balances_sign_and_strips_common_shift():
    x = np.zeros((2, 1, 6))
    x[1] = 1
    y = np.zeros_like(x)
    y[1] = [1, 1, -1, 0, 1, -1]
    r = direction(x, y)
    assert r["changed"] == 4 and r["pair_acc"] == 0.75
    assert r["balanced"] == 0.5 and r["interaction_accuracy"] == 0.5
    assert direction(y, y)["interaction_accuracy"] == 1
    assert np.isnan(direction(x, x)["balanced"])
    assert np.isnan(direction(x, y, 1)["accuracy"])


def test_foot_geometry_uses_world_origin_and_nearest_top():
    box = np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.0]])
    z = {"top": np.tile(box, (1, 15, 1, 1)), "origin": np.array([[10.0, 0.0, 0.0]])}
    z["top"][0, 4, :, 0] += 0.5
    feet = np.array([[[[10.6, 0.1, 0.0], [10.24, 0.1, 0.0]]]])
    m, d = geometry(z, feet, 0)
    np.testing.assert_allclose(m[0, 0, :, 0], [0.1, -0.04])
    np.testing.assert_allclose(d[0, 0, :, 0], [0.0, 0.14], atol=1e-6)


def test_paired_fit_excludes_constant_group_terms_and_sham():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 8, 6, 4))
    y = rng.normal(size=(2, 8, 6))
    score = regress(x, y, x, "paired")
    y += rng.normal(size=(1, 8, 6))
    y[:, :, 5] = 100
    np.testing.assert_allclose(score, regress(x, y, x, "paired"))
    with pytest.raises(ValueError):
        regress(x, y, x, "bad")


def test_group_holdout_excludes_both_swap_directions():
    def fixture(seed):
        rng = np.random.default_rng(seed)
        x = {
            k: rng.normal(size=(2, 64, 6, 3))
            for k in ("kin", "full", "actual", "noforce")
        }
        x["wm"] = rng.normal(size=(2, 64, 6))
        x["event"] = rng.normal(size=(2, 64, 6))
        x["group"] = np.broadcast_to((np.arange(64) % 4)[None, :, None], (2, 64, 6))
        return x

    train, test = fixture(1), fixture(2)
    a = predict(train, test)
    train["event"][:, ::4] = 1e5
    test["event"] *= 0
    b = predict(train, test)
    for key in a:
        np.testing.assert_array_equal(a[key][:, ::4], b[key][:, ::4])


def test_strict_reversal_excludes_ties_and_copy():
    from scripts.online.tri_stone_recombine_report import reversals

    y = np.array([[[1, 0, 0, 0, 0, 0]], [[0, 1, 0, 0, 0, 1]]])
    assert reversals(y) == {
        "flip_pairs": 1,
        "flip_starts": 1,
        "stable_pairs": 0,
        "tied_pairs": 9,
    }
