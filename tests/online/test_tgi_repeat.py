"""CPU-only checks on interventions, recorded pairs and terrain generation."""

import numpy as np
import pytest
import torch

from scripts.online.audit_tgi_repeat import paired, region
from scripts.online.validate_tgi_cold import layouts, remove_height_features


def test_mask_and_mean_controls_keep_fpm_centers():
    x = torch.full((1, 2, 51), 2.0)
    x[0, :, :2] = torch.tensor([[0.2, 0.1], [0.4, -0.1]])
    x[0, 0, 2:4] = torch.tensor([0.1, 0.3])
    original = x.clone()
    for arm in ("filled", "centers_only", "constant"):
        y = remove_height_features(x.flatten(1), arm, 0.3).view_as(x)
        torch.testing.assert_close(y[..., :2], x[..., :2])
        assert torch.allclose(
            y[0, 0, 2:], torch.tensor(0.2 if arm == "filled" else 0.3)
        )
        assert torch.allclose(y[0, 1, 2:], torch.tensor(0.3))
        torch.testing.assert_close(x, original)
    with pytest.raises(ValueError):
        remove_height_features(torch.zeros(2, 200), "filled", 0.3)


def test_layouts_preserve_difficulty_and_do_not_overlap():
    old = layouts()
    new = layouts(2)
    assert len(old) == len(new) == 30
    for (k, a), (key, b) in zip(old, new, strict=True):
        assert k != key and a.seed != b.seed
        assert (a.kind, a.difficulty) == (b.kind, b.difficulty)
    with pytest.raises(ValueError):
        layouts(-1)


def test_paired_reorders_and_guards_against_unmatched_trials():
    manifest = {
        "tiles": [{"tile": k, "geometry": k} for k in ("a", "b")],
        "repeats": 2,
        "actor_key": "ema",
        "round": 5000,
        "seed": 1,
        "sha256": "cp",
    }
    meta = {"actor_key": "ema", "round": 5000, "initial_sha256": "start"}
    rows = [
        {
            "tile": k,
            "repeat": r,
            "passed": int(k == "a"),
            "farthest_m": 3.0,
            "kind": "gaps",
            "seed": 1,
        }
        for k in ("a", "b")
        for r in range(2)
    ]
    obs = dict(**meta, flatten_heights=False, rows=rows)
    alt = dict(
        **meta, flatten_heights=True, rows=[dict(r, passed=0) for r in reversed(rows)]
    )
    report = paired(manifest, obs, alt)["all"]
    assert report["observed_only"] == 2 and report["min_net_omit_one_layout"] == 0
    for changes in (
        {"initial_sha256": "wrong"},
        {"sha256": "wrong"},
        {"rows": rows[:-1]},
        {"rows": rows + rows[:1]},
    ):
        with pytest.raises(ValueError):
            paired(manifest, obs, {**alt, **changes})


def test_foot_zones_require_support_and_exclude_wall_force():
    assert region(np.array([95, 5, 0, 0])) == "rear"
    assert region(np.array([5, 5, 90, 0])) == "front"
    assert region(np.array([50, 50, 0, 0])) == "mixed"
    assert region(np.array([0, 0, 100, -10])) == "unresolved"
    assert region(np.array([0, 0, 34, 0])) == "unresolved"


def test_measurement_noise_arm_is_separate_from_height_flattening():
    from scripts.online.audit_tgi_repeat import compare_arms

    manifest = {
        "tiles": [{"tile": "x", "geometry": "hash"}],
        "repeats": 1,
        "actor_key": "ema",
        "round": 5000,
        "seed": 111,
        "sha256": "cp",
    }
    row = {
        "tile": "x",
        "repeat": 0,
        "kind": "stairs",
        "seed": 111,
        "farthest_m": 7.7,
        "passed": 1,
    }
    obs = {
        "actor_key": "ema",
        "round": 5000,
        "initial_sha256": "first",
        "flatten_heights": False,
        "rows": [row],
    }
    data = {
        "observed": obs,
        "flattened": {**obs, "flatten_heights": True},
        "noisy": {**obs, "sensor_noise_seed": 99, "rows": [{**row, "passed": 0}]},
    }
    assert (
        compare_arms(manifest, data)["observed_vs_noisy"]["all"]["observed_only"] == 1
    )
    data["noisy"]["sensor_noise_seed"] = None
    with pytest.raises(ValueError):
        compare_arms(manifest, data)
