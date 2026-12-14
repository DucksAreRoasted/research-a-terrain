import numpy as np
import pytest

from scripts.online.tri_selection import components, scores


def test_both_orders_reconstruct_winner():
    a = np.tile([2.0, -4.0, 6.0, 8.0], (5, 1))
    v = components(a, np.arange(5))
    np.testing.assert_allclose(v["selected"], [0, 2, -4, 6, 8])
    for x, y in [("leg", "direction"), ("direction_first", "leg_last")]:
        np.testing.assert_allclose(
            v["uniform"] + v["gate"] + v[x] + v[y], v["selected"]
        )
    np.testing.assert_allclose(v["direction"], [0, 3, -3, -1, 1])
    with pytest.raises(ValueError):
        components(a, np.arange(1, 6))


def test_late_contrasts():
    late = np.array([[3.0, 1.0, -5.0, 7.0]])
    early = np.array([[1.0, -1.0, 0.0, 1.0]])
    full = early + late
    np.testing.assert_allclose(
        scores(full, late, "direction", 0), early + [[2, 2, 1, 1]]
    )
    np.testing.assert_allclose(scores(full, late, "contrast", 0), early + 1.5)
    np.testing.assert_allclose(scores(full, late, "all", 0), early)
    for mode in ["all", "direction", "contrast"]:
        np.testing.assert_allclose(scores(full, late, mode, 1), full)
