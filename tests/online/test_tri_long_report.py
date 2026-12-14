import numpy as np
import pandas as pd

from scripts.online.tri_long_report import HORIZONS, SCORES, decide, penalty, risk


def test_risk_requires_post_contact_and_live_window():
    trace = np.zeros((8, 4, 2, 2))
    trace[2:, :, 1] = [1, 0.1]
    trace[2, :, 1, 1] = 100
    trace[0, :, 0] = [1, 100]
    trace[2:4, 1] = 0
    failed = np.zeros((8, 4), bool)
    failed[6, 2] = True
    contact = np.full((8, 4, 2), 0.75)
    contact[:, 3] = 0.49
    np.testing.assert_allclose(
        risk(trace, contact, failed), [6, np.nan, np.nan, np.nan]
    )


def test_penalty_abstains_on_incomplete_bank():
    r = np.ones((2, 5, 4))
    r[:, 0, :2] = np.nan
    r[1, 2, :3] = np.nan
    cost, valid = penalty(r)
    assert valid.tolist() == [True, False]
    np.testing.assert_array_equal(cost[0], 1)
    np.testing.assert_array_equal(cost[1], 0)


def test_reward_and_risk_separable_without_labels():
    values = {}
    for h in HORIZONS:
        for key in SCORES:
            values[f"score{h}_{key}"] = [0, 0.01, 0.02 if h > 32 else -1, -1, -1, 100]
            values[f"risk{h}_{key}"] = [0, 10 if h == 64 else 0, 10, -1, -1, 0]
    x = pd.DataFrame(values)
    rules = {k: i.item() for k, i, _ in decide(x)}
    assert rules["r32"] == rules["r32_p32_0.005"] == 1
    assert rules["r64"] == 2
    assert rules["r32_p64_0.005"] == rules["r64_p64_0.005"] == 0
    assert rules == {k: i.item() for k, i, _ in decide(x.assign(post_mm=np.arange(6)))}
