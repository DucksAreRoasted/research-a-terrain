import numpy as np
import pytest

from scripts.online.tri_stone_horizon import compare, menu, scores


def fixture():
    valid = np.arange(5)[:, None] < np.array([5, 3, 4, 5, 5, 1])
    return {
        "valid": valid,
        "order": np.arange(6),
        "reward": np.ones((5, 6)),
        "loaded": np.full((5, 6), 10),
        "steady": np.full((6, 2, 10), -1),
        "x": np.broadcast_to(np.arange(5)[:, None], (5, 6)),
    }


def test_no_post_failure_credit_and_sham_not_in_equal_window():
    z = fixture()
    a = scores(z, 5)
    np.testing.assert_allclose(a["equal"][:5], 1 + 0.99 + 0.99**2)
    np.testing.assert_array_equal(a["loaded"], [50, 30, 40, 50, 50, 10])
    np.testing.assert_array_equal(a["distance"], [4, 2, 3, 4, 4, 0])
    np.testing.assert_allclose(a["reward"][1], 1 + 0.99 + 0.99**2)
    np.testing.assert_array_equal(scores(z, 2)["survival"], [2, 2, 2, 2, 2, 1])


def test_complete_40ms_before_cutoff():
    z = fixture()
    z["steady"][0, 0, :4] = [0, 10, 11, 0]
    assert scores(z, 3)["support"][0] == 2
    assert scores(z, 4)["support"][0] == 3


def test_menu_and_ties():
    order = np.roll(np.arange(6), 2)
    np.testing.assert_array_equal(menu({"order": order})[0], np.argsort(order))
    with pytest.raises(AssertionError):
        menu({"order": np.zeros(6, dtype=int)})
    x = np.array([[3, 3, 2, 1, 0, 8]])
    y = np.array([[0, 1, 1, 1, 1, 1]])
    result = compare(x, y)
    assert result["chosen"] == 0
    assert result["tie_average"] == 0.5 and result["ties"] == 1


def test_terminal_disjoint_layout_and_no_sham_or_test_outcome_leak():
    from scripts.online.tri_stone_terminal import predict

    def data(seed):
        rng = np.random.default_rng(seed)
        return {
            "tile": np.arange(64) % 8,
            "short": rng.normal(size=(64, 6)),
            "future": rng.normal(size=(64, 6)),
            **{
                k: rng.normal(size=(64, 6, 3))
                for k in ("action", "wm_end", "actual_end")
            },
        }

    train, test = data(1), data(2)
    mask = test["tile"] == 3
    a = predict(train, test)
    train["future"][train["tile"] == 3] += 100 * np.arange(6)
    train["future"][:, 5] += 200
    test["future"] *= 0
    test["wm_end"][:, :, 0] += 100
    b = predict(train, test)
    for key in ("wm_end", "blend_wm_end", "action", "blend_actual_end"):
        np.testing.assert_allclose(a[key][mask], b[key][mask], atol=1e-10)
    assert not np.allclose(a["wm_end"][~mask], b["wm_end"][~mask])


def test_survivors_exclude_dead_and_sham():
    from scripts.online.tri_stone_horizon import survivors

    x = np.array([[2, 1, 3, 0, 0, 4]])
    y = np.array([[True, False, False, False, False, False]])
    alive = np.array([[True, True, False, False, False, True]])
    result = survivors(x, y, alive)
    assert result["live_pairs"] == 1 and result["live_accuracy"] == 1
    assert np.isnan(survivors(x, y, ~alive)["live_accuracy"])
