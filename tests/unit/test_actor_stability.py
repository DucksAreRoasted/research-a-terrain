import json
import unittest

import numpy as np

from experiments.actor.stability_report import compare, summary

PLAN = {"resamples": 1000, "seed": 712}


class StabilityTest(unittest.TestCase):
    def test_crossed_pairing(self):
        # For opposite tile effects with fixed stratum totals, no bootstrap noise.
        a = np.ones((5, 4, 6))
        a[:, 2:] = -1
        result = summary(a, ["a", "a", "b", "b"], PLAN)
        self.assertEqual(result["distance_m"]["ci95"], [0, 0])
        self.assertEqual(result["pass_rate"]["positive_seeds"], 0)

    def test_seed_variability_counts(self):
        a = np.ones((5, 12, 6))
        a[0] = -10
        r = compare(a, ["a"] * 12, PLAN)
        self.assertEqual(r["all"]["distance_m"]["positive_seeds"], 4)
        self.assertFalse(r["all"]["distance_m"]["stable"])
        self.assertEqual(r["new_seeds"]["distance_m"]["ci95"], [1, 1])

    def test_separate_endpoints(self):
        a = np.ones((5, 12, 6))
        a[:, :, 1] = 0
        r = compare(a, ["a"] * 12, PLAN)
        self.assertTrue(r["all"]["distance_m"]["stable"])
        self.assertFalse(r["all"]["pass_rate"]["stable"])
        json.dumps(r, allow_nan=False)

    def test_shared_tiles_not_independent_runs(self):
        a = np.zeros((5, 2, 6))
        a[:, 0] = 1
        r = summary(a, ["a"] * 2, PLAN)
        self.assertEqual(r["distance_m"]["ci95"], [0, 1])
