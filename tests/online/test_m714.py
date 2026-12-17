from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def metric(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/online")
    )
    import m714_report

    return m714_report


def test_transfers_need_three_stable_samples_and_alternation(metric):
    load = np.zeros((24, 2, 2))
    load[0:3, :, 0] = 200
    load[4:7, :, 0] = 200
    load[8:10, :, 1] = 200
    load[10, 0, 1] = 200
    load[12:16, :, 0] = 200
    load[16:20, :, :] = 200
    load[20:24, :, 1] = 200
    np.testing.assert_array_equal(metric.transfers(load), [3, 1])


def test_progress_and_no_fall_are_both_required(metric):
    x = np.zeros((100, 4, 11))
    x[-1, :, 0] = 0.21
    x[7, 1, 0] = 0.03
    x[1, 2, 9] = 1
    for j in range(4):
        x[10 + j * 15 : 15 + j * 15, :, 7 + j % 2] = 200
    x[:, 3, 8] = 0
    np.testing.assert_array_equal(metric.feasible(x), [True, False, False, False])


def test_both_controls_excluded_from_effect(metric):
    v = np.zeros((2, 2, 10))
    v[:, 1, [0, 9]] = 1
    v[0, 1, 2:4] = 1
    v[1, 0, 3] = 1
    np.testing.assert_array_equal(metric.delta(v), [0.25, -0.125])


def test_contact_regime_is_bilateral(metric):
    from m715_noise import regime

    f = torch.zeros(4, 2, 3)
    f[:, :, 2] = torch.tensor([[0, 0], [60, 200], [410, 10], [200, 60]])
    assert regime(f).tolist() == [0, 6, 12, 9]
