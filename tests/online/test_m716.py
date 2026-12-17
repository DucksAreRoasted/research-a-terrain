from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def rank(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/online")
    )
    import m716_rank

    return m716_rank


def test_pairwise_center_is_difference_loss(rank):
    rng = np.random.default_rng(41)
    x = rng.normal(size=(8, 9, 5))
    y = rng.normal(size=(8, 9))
    beta = rank.fit(x, y, 1)
    np.testing.assert_allclose(
        rank.fit(x + rng.normal(size=(8, 1, 5)), y + rng.normal(size=(8, 1)), 1), beta
    )
    np.testing.assert_allclose(rank.fit(x[:, ::-1], y[:, ::-1], 1), beta)
    dx = (x[:, :, None] - x[:, None, :]).reshape(-1, 5)
    dy = (y[:, :, None] - y[:, None, :]).flatten()
    penalty = np.diag((dx**2).mean(0))
    np.testing.assert_allclose(
        beta, np.linalg.solve(dx.T @ dx / len(dx) + penalty, dx.T @ dy / len(dy))
    )


def test_no_simulator_data_in_score(rank, tmp_path):
    rng = np.random.default_rng(56)
    x = rng.normal(size=(100, 4, 2, 2, 10, 23)).astype("f")
    p = rng.normal(size=(2, 100, 2, 2, 10, 11)).astype("f")
    x[..., 9] = 0
    p[..., 9] = 0
    x[60, 1, ..., 9] = 1
    np.save(tmp_path / "particles_1.npy", p)
    np.save(tmp_path / "traces_1.npy", x)
    a, _, _ = rank.dataset(tmp_path, 1)
    x[:, [0, 2, 3]] = 0
    x[61:, 1] = 100
    x[:, 1, :, :, 9] = 999
    np.save(tmp_path / "traces_1.npy", x)
    b, _, _ = rank.dataset(tmp_path, 1)
    for mode in rank.MODES:
        np.testing.assert_array_equal(a[mode], b[mode])


def test_auc_ties_and_noninformative_windows(rank):
    a = rank.auc(
        np.array([[0, 1, 2], [0, 1, 1], [1, 1, 1]]),
        np.array([[1, 0, 0], [0, 1, 0], [1, 1, 1]]),
    )
    np.testing.assert_allclose(a, [0, 0.75, np.nan])


def test_preview_keeps_feasible_nominal_and_prefers_valid_rescue(rank):
    from m717_eval import choose

    v = np.zeros((100, 3, 3, 11))
    v[..., 6] = 1
    v[-1, ..., 0] = 0.35
    for k in range(5):
        v[10 + k * 15 : 20 + k * 15, ..., 7 + k % 2] = 200
    v[:, 0, 0, 6] = 0.9
    v[60, 1:, 0, 9] = 1
    v[85, 1:, 1, 9] = 1
    v[65, 2, 2, 9] = 1
    _, pick = choose(v)
    np.testing.assert_array_equal(pick, [0, 2, 1])
    np.testing.assert_array_equal(choose(v[:45])[1], [0, 0, 0])


def test_teacher_uses_finite_predictions_without_outcomes(rank):
    from m717_decisions import select

    v = np.zeros((100, 2, 9, 11))
    v[..., 6] = 1.0
    v[-1, ..., 0] = 0.4
    for k in range(4):
        v[10 + k * 15 : 20 + k * 15, ..., 7 + k % 2] = 240
    v[20, 1, :, 9] = 1
    v[20, 1, 5, 9] = 0
    assert select(v).action.tolist() == ["nominal", "flex+"]
    v[20, 1, 0, 9] = np.nan
    with pytest.raises(ValueError):
        select(v)
