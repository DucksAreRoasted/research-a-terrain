import unittest

import numpy as np

from experiments.world_model.audit_dataset import summary
from experiments.world_model.audit_overlap import fingerprints


class WorldDatasetTest(unittest.TestCase):
    def test_overlap_keys_include_labels_and_normalize_signed_zero(self):
        x = np.array([[0.0], [-0.0], [0.0]])
        a, b, c = fingerprints(x, np.array([1.0, 1.0, 2.0]))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        with self.assertRaises(ValueError):
            fingerprints(np.array([np.nan]))

    def test_windows_exclude_short_episodes_and_partial_tails(self):
        row = {
            "status": "timeout",
            "frames": 1,
            "empty_frames": 0,
            "physics_intervals": 10,
            "obstacle_steps": 0,
            "wm_invalid": 0,
            "terrain_points": 68,
            "mask_mismatch": 0,
            "contact_lr": [1, 0],
            "touchdown_lr": [0, 0],
            "liftoff_lr": [0, 0],
        }
        stats = summary(
            [dict(row, full_steps=31, tail_ms=18), dict(row, full_steps=33, tail_ms=0)]
        )
        self.assertEqual(stats["windows"]["32"], 2)
        self.assertEqual(stats["windows"]["1"], 64)
        self.assertEqual(stats["partial_tails"], 1)
