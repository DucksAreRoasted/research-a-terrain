import numpy as np
import pytest
import torch

pytest.importorskip("pandas")
from scripts.online.tri_feedback_collect import merge, terrain
from scripts.online.tri_feedback_report import allocation


def test_split_feedback_inputs_independently():
    a = torch.zeros(3, 96)
    b = torch.ones_like(a)
    assert torch.equal(merge(1, a, b) + merge(2, a, b), b)
    assert merge(1, a, b).sum() == 3 * 67
    assert merge(2, a, b).sum() == 3 * 29
    assert torch.equal(merge(120, a, b), a)
    assert torch.equal(merge(127, a, b), b)


def test_globally_clipped_coordinates_do_not_change_missing_markers():
    a = torch.zeros(2, 2, 2)
    b = torch.full_like(a, 2.0)
    z = torch.full((2, 2, 49), 2.0)
    x = terrain(8, (a, b), z).reshape(2, 2, 51)
    assert (x[..., :2] == 1).all() and (x[..., 2:] == 2).all()
    assert (terrain(16, (a, b), z).reshape(2, 2, 51)[..., :2] == 0).all()


def test_allocation_shared_effect_and_negative_effect():
    k = np.arange(128)
    err = 2.0 + (k & 1 > 0) * 0.5 - (k & 24 == 24)
    phi = allocation(np.stack([err, err * 3]))
    np.testing.assert_allclose(phi[0], [-0.5, 0, 0, 0.5, 0.5, 0, 0])
    np.testing.assert_allclose(phi[1], 3 * phi[0])
    with pytest.raises(ValueError):
        allocation(err[:64])


def test_short_interventions_release_exactly_on_schedule():
    from scripts.online.tri_feedback_collect import intervention

    assert [intervention(1016, i) for i in range(4)] == [0, 16, 0, 0]
    assert [intervention(2127, i) for i in (0, 7, 8, 31)] == [127, 127, 0, 0]
    assert [intervention(3002, i) for i in (0, 23, 24, 31)] == [0, 0, 2, 2]
    assert all(intervention(120, i) == 120 for i in range(32))
