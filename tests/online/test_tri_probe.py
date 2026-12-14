"""Offline checks of causal pairing, interventions, inference features and scoring."""

import numpy as np
import pytest
import torch

from scripts.online.tri_analyze import first, returns, unsupported
from scripts.online.tri_gate import matrix
from scripts.online.tri_probe import event_start, guided_cases, modify, scene


def test_h_only_interventions_preserve_coordinates_and_masks():
    x = torch.linspace(-0.7, 0.7, 204).reshape(2, 102)
    x[0, 3::3] = 2.0
    x[1, 2:51] = 2.0
    perm = torch.arange(48, -1, -1, dtype=x.dtype)
    source = x.view(2, 2, 51)
    for key in ("flat", "shuffle", "zero"):
        y = modify(x, perm, key).view_as(source)
        assert torch.equal(y[:, :, :2], source[:, :, :2])
        if key != "zero":
            assert torch.equal(y == 2, source == 2)
        if key == "shuffle":
            assert torch.equal(y[..., 2:].sort()[0], source[..., 2:].sort()[0])
            assert not torch.equal(y, source)
        if key == "zero":
            assert y[..., 2:].count_nonzero() == 0


def test_event_schedule_excludes_absent_and_prefers_coverage():
    fork = event_start([1500, 1511, 1700, 1000000], 240)
    assert fork == 144
    with pytest.raises(ValueError):
        event_start([1000000], 240)


def test_guided_depends_on_elevated_onsets_only():
    p = np.array([[[[1.5, 4.0, 0.0]]], [[[2.0, 4.1, 0.12]]], [[[2.1, 4.1, 0.12]]]])
    c = np.array([[[0.0]], [[1.0]], [[1.0]]])
    cases = guided_cases(p, c)
    assert cases["rise"][1] == pytest.approx(1.93)
    assert cases["rim_left"][3] == pytest.approx(0.10)
    with pytest.raises(ValueError):
        guided_cases(p, np.ones_like(c))


def test_scene_geometric_consistency():
    atlas = scene("random_boxes", 1.95, 0.14, 0.10)
    xy = torch.tensor([[1.0, 4.0], [2.0, 4.0], [2.0, 3.8], [2.5, 4.0]])
    assert torch.allclose(
        atlas.lookup("cpu").query(xy)[0], torch.tensor([0.0, 0.14, 0.0, 0.0])
    )
    with pytest.raises(ValueError):
        scene("stairs", 0.4, 0.1)


def test_contacts_and_absorbing_failure():
    fail = np.array([[False, False], [True, False], [False, False]])
    np.testing.assert_array_equal(first(fail), [1, -1])
    np.testing.assert_allclose(returns(np.ones_like(fail, float), fail), [1.99, 2.9701])
    pos = np.zeros((3, 2, 2, 3))
    pos[:, :, :, 0] = 2.0
    pos[:, :, :, 2] = 0.14
    pos[:, 1, :, 0] = 1.0
    np.testing.assert_array_equal(
        unsupported(pos, np.ones_like(pos[..., 0]), ("stairs", 1.95, 0.14, 0.0)),
        [False, True],
    )


def test_decision_inputs_exclude_future_physics():
    row = {
        "mode": "left+",
        "wm_gain": 0.1,
        "model": 2.0,
        "wm_contact_changes": 4,
        "wm_peak_foot_speed": 1.0,
        "wm_min_height": 0.78,
        "wm_ends": 0,
        "air": 0,
    }
    assert np.array_equal(
        matrix([row]),
        matrix([{**row, "real_gain": -9.0, "feet_mm": 999.0, "physics": 1}]),
    )


def test_frame_zero_and_post_contact_separated():
    from scripts.online.tri_analyze import timing

    ref = {
        "depth": np.zeros((3, 1, 2)),
        "b_scan": np.zeros((11, 1, 102)),
        "b_target": np.zeros((11, 1, 29)),
        "state": np.zeros((11, 1, 71)),
        "first": np.array([78]),
        "failed": np.zeros((11, 1), dtype=bool),
    }
    edited = {k: v.copy() for k, v in ref.items()}
    edited["depth"][0, 0, 0] = np.nan
    edited["b_scan"][3:, 0, 3] = 0.1
    edited["b_target"][7:, 0, 0] = 0.1
    row = timing(ref, edited, 1, "high")[0]
    assert row["depth_tick"] == 0 and row["scan_tick"] == 3
    assert row["target_tick"] == 7 and not row["precontact_response"]
    edited["b_target"][6, 0, 0] = 0.03
    assert timing(ref, edited, 1, "high")[0]["precontact_response"]
