import numpy as np
import pytest

pytest.importorskip("pandas")
from scripts.online.tri_forced_report import (
    auc,
    compare_events,
    landing_rows,
    valid_prefix,
)


def test_censor_push_or_reset_not_initial_state():
    episode = np.zeros((4, 32), int)
    push = np.zeros_like(episode, bool)
    fallen = push.copy()
    push[0, 0] = True
    push[1, 12] = True
    episode[2, 23:] = 1
    fallen[3, 10] = True
    assert valid_prefix(episode, fallen, push).sum(1).tolist() == [32, 12, 23, 10]


def test_arm_substitution_and_last_five_steps():
    truth = np.zeros((3, 32, 2, 6))
    truth[:, 26, 0, :2] = 1
    pred = truth.copy()
    pred[0, 26, 0, 1] = 0.1
    pred[1, 26, 0, 0] = 0.1
    valid = np.ones((3, 32), bool)
    valid[2, 31] = False
    d = compare_events(
        np.zeros((3, 32, 2)), truth, truth, pred, np.ones((3, 32), bool), valid
    )
    assert d.physical.tolist() == [27, 27, -1]
    assert d.forced.tolist() == [-1, -1, -1]
    assert d.true_contact.tolist() == [-1, 27, -1]
    assert d.true_map_score.tolist() == [27, -1, -1]


def test_same_foot_integral_excludes_impact_and_unloaded_substeps():
    x = np.zeros((40, 1, 2), bool)
    d = {
        "contact": x.copy(),
        "next_contact": x.copy(),
        "load": np.full((40, 1, 10, 2), 30.0),
        "step": np.arange(40)[:, None],
        "solver": np.zeros((40, 1, 10, 2, 2)),
    }
    d["next_contact"][6, 0, 1] = True
    d["solver"][:, :, :, :, 0] = 30
    d["solver"][:, :, :, :, 1] = 10
    d["solver"][7:12, 0, :, 1, 1] = 0.3
    d["solver"][7, 0, :, 1, 0] = 5
    a = np.ones((1, 32, 2, 6))
    rows = landing_rows(
        d, a, a, a, np.array([1]), np.array([0]), np.ones((1, 32), bool)
    )
    assert rows.foot.tolist() == [1]
    assert rows.lead.tolist() == [6]
    assert rows.loaded_ms.item() == 80
    assert rows.slip_mm.item() == pytest.approx(24)
    assert rows.forced_cost.item() == 5


def test_tie_safe_auc():
    y = np.array([False, True, True, False])
    assert auc(y, y) == 1
    assert auc(y, np.ones(4)) == 0.5
    assert np.isnan(auc(~np.ones(4, bool), y))


def test_split_flags_require_a_real_rising_crossing_and_valid_delay():
    from scripts.online.tri_forced_validate import first_events

    pre = np.zeros((3, 4, 2))
    post = pre.copy()
    post[:, 1, 1] = 0.6
    pre[1, 1, 1] = 0.55
    valid = np.ones((3, 4), bool)
    valid[2, 1] = False
    hits = first_events(pre, post, np.full_like(post, 0.4), valid)
    assert hits["binary"].tolist() == [3, -1, -1]
    assert hits["product_30"].tolist() == [-1, -1, -1]
    assert hits["separate"].tolist() == [3, -1, -1]


def test_blind_onset_requires_five_future_steps_and_excludes_impact():
    from scripts.online.tri_forced_blind import pick

    history = np.zeros((3, 3, 2), bool)
    contact = np.zeros((3, 32, 2))
    contact[0, 26:, 1] = 1
    contact[1, 27:, 1] = 1
    history[2, 0, 0] = True
    contact[2, :, 0] = 1
    speed = np.ones_like(contact)
    speed[0, 26, 1] = 10
    pred, score = pick(history, contact, speed, np.full(3, 3))
    np.testing.assert_array_equal(pred, [53, -1, -1])
    np.testing.assert_array_equal(score, [5, -1, -1])
