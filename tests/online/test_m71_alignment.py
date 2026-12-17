"""Guard the temporal convention used by the M7.1-B evaluation."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(
    sys,
    "path",
    [str(Path(__file__).resolve().parents[2] / "scripts/online"), *sys.path],
):
    from m71_eval import physical_velocity


def test_velocity_matches_post_action_frame():
    raw = np.zeros((4, 2, 71))
    raw[:, :, 3] = 1
    raw[:, :, 36] = np.arange(4)[:, None]
    raw[:, :, 41] = np.arange(4)[:, None] * 2
    z = {"raw": raw, "cmd": np.zeros((4, 2, 3))}
    fallback = physical_velocity(z)
    np.testing.assert_array_equal(fallback[:-1, 0, 0], [1, 2, 3])
    np.testing.assert_array_equal(fallback[:-1, 0, 2], [2, 4, 6])
    q = raw[:, :, 3:7].copy()
    q[-1, :, 0] = 0
    q[-1, :, 3] = 1
    z.update(
        post_velocity=np.concatenate([raw[1:, :, 36:42], raw[-1:, :, 36:42]]),
        post_orientation=q,
    )
    velocity = physical_velocity(z)
    np.testing.assert_array_equal(velocity[:-1], fallback[:-1])
    np.testing.assert_array_equal(velocity[-1, :, 0], [-3, -3])
    np.testing.assert_array_equal(raw[-1, :, 3], [1, 1])
