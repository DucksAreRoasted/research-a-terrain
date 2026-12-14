import numpy as np

from scripts.online.tri_bilateral import measure


def trace():
    force = np.zeros((192, 1, 10, 2))
    slip = np.zeros_like(force)
    force[1:6, ..., 0] = 20
    force[11:16, ..., 1] = 30
    slip[..., 0] = 0.1
    slip[..., 1] = 0.2
    return force, slip, np.zeros((192, 1), bool), np.ones((192, 1))


def test_two_landings_and_unloaded_samples():
    a = measure(*trace()).iloc[0]
    assert a.side == 0 and a.first_ms == 20
    np.testing.assert_allclose([a.post_mm, a.second_post, a.sum_post], [8, 16, 24])
    np.testing.assert_allclose(
        [a.total800, a.lead800, a.other800, a.late800], [30, 10, 20, 20]
    )
    np.testing.assert_allclose([a.fixed120, a.fixed192, a.rate800], [30, 30, 0.15])
    assert a.duration400 == 200 and a.both400 == 1


def test_one_foot_and_censoring():
    force, slip, failed, up = trace()
    force[11:, ..., 1] = 0
    failed[22] = True
    a = measure(force, slip, failed, up).iloc[0]
    assert a.both400 == 0 and np.isnan(a.sum_post)
    assert np.isnan(a.total800) and np.isnan(a.fixed120)
    np.testing.assert_allclose(a.total400, 10)
    force[:] = 0
    a = measure(force, slip, failed, up).iloc[0]
    assert a.side == -1 and np.isnan(a.post_mm) and np.isnan(a.total400)


def test_tie_and_first_spurious_contact():
    force, slip, failed, up = trace()
    force[0, 0, :2, 0] = 40
    force[1:6, ..., 1] = 50
    a = measure(force, slip, failed, up).iloc[0]
    assert a.tie and a.side == 1 and a.first_ms == 20
    np.testing.assert_allclose([a.total800, a.fixed192], [50, 50.4])
