import unittest

import numpy as np

from experiments.query.edge_gradient import GROUPS, evaluate, maps, synthetic
from research_a.terrain_query.query import GRID


class EdgeGradientTest(unittest.TestCase):
    def test_proxy_differences(self):
        report = synthetic()
        self.assertEqual(len(report), 4)
        for scene in report.values():
            for stats in scene.values():
                self.assertGreater(stats["points"], 0)
                self.assertLess(stats["center_max"], 3e-4)
                self.assertLess(stats["point_max"], 3e-4)

    def test_guard_and_mask(self):
        x = GRID[..., 0]
        z = np.where(x >= 0, 0.15, 0.0)
        ms = maps(z, x < 0.2)
        points = np.array([[-0.007, 0.013], [0.193, 0.013], [1.7, 0.0], [0.067, 0.013]])
        results = {k: evaluate(ms, points, k) for k in GROUPS}
        for k, (h, g, use, _) in results.items():
            self.assertFalse(use[2])
            np.testing.assert_array_equal(g[~use], 0)
            self.assertTrue(np.isnan(h[2]))
            if k.startswith("A"):
                np.testing.assert_array_equal(h, results["A"][0])
                self.assertTrue(np.isnan(h[0]))
            if k in ("C", "D", "E"):
                np.testing.assert_array_equal(h, results["C"][0])
                self.assertTrue(np.isnan(h[1]))
        self.assertAlmostEqual(results["C"][1][0, 0], 7.5, places=4)
        self.assertGreater(results["AE"][1][-1, 0], 0)
