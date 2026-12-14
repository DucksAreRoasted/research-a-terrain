import numpy as np
import pytest
import torch

pytest.importorskip("pandas")
from research_a.online.policy import flat_returns
from scripts.online.tri_value_extend import valid
from scripts.online.tri_value_report import tail, total


def test_tail_excludes_completed_rewards_and_stops_at_fall():
    x = np.zeros((2, 9, 2))
    x[:, 5:, 0] = [300, 1, 2, 1000]
    x[:, 5, 1] = 7
    x[:, -1, 1] = 3
    alive = np.ones((2, 9))
    alive[1, 7] = 0
    v, r, end, weights = tail(x, 6, alive)
    np.testing.assert_allclose(v, 7)
    np.testing.assert_allclose(r, [1 + 0.99 * 2 + 0.99**2 * 1000, 1 + 0.99 * 2])
    np.testing.assert_allclose(end, [0.99**3 * 3, 0])
    assert not weights[:, :6].any()


def test_physical_return_matches_training_formula_and_gap_identity():
    rng = np.random.default_rng(10)
    x = rng.normal(size=(4, 32, 2))
    alive = rng.uniform(0.9, 1, (4, 32))
    flags = torch.zeros(32, 4, dtype=torch.bool)
    flags[0, 0] = True
    flags[25, 1] = True
    flags[26, 2] = True
    cut = np.array([6, 31, 32, 32])
    rewards = torch.tensor(x[:, :, 0].T)
    values = torch.tensor(np.column_stack([np.zeros(4), x[:, :, 1]]).T)
    result, _ = flat_returns(
        rewards, torch.tensor(alive.T), values, flags, event_delay=5
    )
    np.testing.assert_allclose(total(x, cut, alive), result.numpy())
    v, r, end, _ = tail(x, cut, alive)
    discounts = np.cumprod(0.99 * alive, axis=1)[np.arange(4), cut - 1]
    np.testing.assert_allclose(
        total(x, cut, alive) - total(x, 32, alive),
        discounts * (v - r - end),
        atol=1e-12,
    )
    with pytest.raises(ValueError):
        tail(x, 0, alive)


def test_censor_only_interruption_before_absorbing_failure():
    f = np.zeros((5, 12), bool)
    f[:3, 8] = True
    t = np.zeros_like(f)
    t[0, 10] = True
    t[1, 7] = True
    p = np.zeros_like(f)
    p[2, 8] = True
    p[3, 0] = True
    p[4, 3] = True
    np.testing.assert_array_equal(valid(f, t, p), [True, False, False, True, False])


def test_onset_ignores_reset_and_phases_partition_discounted_trace():
    from scripts.online.tri_value_phase import onset, parts, realized

    contact = np.zeros((10, 3, 2), bool)
    contact[3:, 0, 1] = True
    contact[6:, 1, 0] = True
    contact[0, 2, 0] = True
    contact[2, 2, 0] = True
    failed = np.zeros((10, 3), bool)
    failed[5, 1] = True
    first = onset(contact, failed, 3)
    np.testing.assert_array_equal(first, [3, 10, 10])
    err = realized(np.ones_like(failed, dtype=float), failed)
    assert err[5, 1] > 0 and err[6, 1] == 0
    masks = parts(err, first)
    assert np.all(sum(masks.values()) == 1)
    assert masks["next5"][:, 0].sum() == 5
    assert masks["later"][9, 0] and masks["none"][:, 1:].all()
