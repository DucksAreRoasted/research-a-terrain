import numpy as np

from scripts.online.tri_stone_shift import SHIFTS, atlas_for
from scripts.online.tri_stone_shift_report import margin, onset


def test_selective_shift_matches_full_controls():
    a, b = [atlas_for(SHIFTS, flag) for flag in (True, False)]
    orig = a.tiles[SHIFTS.index(0)][0]
    for cm, (x, _), (y, _) in zip(SHIFTS, a.tiles, b.tiles, strict=True):
        for i, (p, q, r) in enumerate(zip(x, y, orig, strict=True)):
            np.testing.assert_array_equal(q.top[:, [0, 2]], r.top[:, [0, 2]])
            np.testing.assert_array_equal(p.top, q.top if 2 <= i < 17 else r.top)
            expected = (
                (r.top[:, 1] + cm / 100).clip(0, 8) if 2 <= i < 152 else r.top[:, 1]
            )
            np.testing.assert_allclose(q.top[:, 1], expected)


def test_onset_preserves_foot_and_row_over_tick_boundary():
    f = np.zeros((3, 1, 10, 2, 10))
    f[0, 0, 8:, 0, 0] = 20
    f[1, 0, 0, 0, 0] = 20
    f[1, 0, 1:3, 1, 1] = 40
    f[1, 0, 3, 1, 2] = 40
    f[2] = 100
    x = onset(f, np.array([[True], [True], [False]]))
    assert x[0, 0, 0] == 8 and (x >= 0).sum() == 1
    assert (onset(f, np.ones((3, 1), bool), 35, 20) < 0).all()


def test_signed_rectangular_margin():
    top = np.array([[[[0, 1, 0], [1, 2, 0]], [[0, 3, 0], [1, 4, 0]]]] * 3)
    x = margin(np.array([[0.5, 1.5], [0.5, 2.2], [-0.1, 3.4]]), top)
    np.testing.assert_allclose(x, [0.5, -0.2, -0.1])
