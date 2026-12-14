import numpy as np
import pytest
import torch

from scripts.online.tri_stone_early import folds, predict
from scripts.online.tri_stone_rescue import pulses


def test_same_tail_while_shifting_intervention():
    class Joints:
        names = tuple(
            f"{leg}_{joint}_{axis}_joint"
            for leg in ("left", "right")
            for joint in ("hip", "ankle")
            for axis in ("roll", "pitch")
        )

    early = pulses(Joints, torch.zeros(1), -1, 10)
    late = pulses(Joints, torch.zeros(1), -1, 25)
    torch.testing.assert_close(early[15:, 0], late[:17, 0])
    torch.testing.assert_close(early - early[:, :1], late - late[:, :1])
    assert not early[17:].any()
    shifted = pulses(Joints, torch.zeros(1), -1, 10, delay=15)
    torch.testing.assert_close(shifted[15:], late[:17])
    torch.testing.assert_close(shifted[:15], early[:15, :1].expand(-1, 7, -1))


def test_folds_exclude_both_shared_seed_and_shared_geometry():
    seed = np.repeat([1, 2], 8)
    group = np.tile(np.arange(4), 4)
    used = np.zeros(16, int)
    for tr, te in folds(seed, group):
        used[te] += 1
        assert not set(seed[tr]) & set(seed[te])
        assert not set(group[tr]) & set(group[te])
    assert (used == 1).all()
    with pytest.raises(ValueError):
        list(folds(seed, seed))


def test_training_cannot_see_test_outcomes_or_common_offsets():
    seed = np.repeat([1, 2], 8)
    group = np.tile(np.arange(4), 4)
    x = np.random.default_rng(13).normal(size=(16, 7, 3))
    y = (x[:, :, :1] > 0).astype(float)
    expected = predict(x, y, seed, group)
    np.testing.assert_allclose(expected, predict(x + 10, y, seed, group), atol=1e-10)
    y[(seed == 1) | (group == 0)] = 0
    te = (seed == 1) & (group == 0)
    np.testing.assert_allclose(expected[te], predict(x, y, seed, group)[te])


def test_cross_seed_scoring_does_not_rank_identical_actions():
    import pandas as pd

    from scripts.online.tri_stone_early import evaluate

    first = pd.DataFrame(
        {
            "seed": np.repeat([1, 2], 8),
            "side": np.tile([-1, 1], 8),
            "start": np.arange(16),
        }
    )
    y = {k: np.eye(16, 13) for k in ("joint", "alive", "fourth")}
    raw = np.ones((16, 13, 97))
    raw[:, 1, 65:] = 2
    s = evaluate(first, y, raw)
    assert not s["wm16_joint"].any()
    assert s["wm32_joint"].shape == (16, 13)
