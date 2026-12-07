import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from experiments.actor.touchdown_probe import quality
from experiments.actor.touchdown_report import bootstrap, stats


class ProbeTest(unittest.TestCase):
    def test_void_and_margin(self):
        with patch("experiments.actor.touchdown_probe.surface") as surface:
            surface.return_value.sample.side_effect = lambda p: np.where(
                p[..., 0] > 0.12, np.nan, 0.0
            )
            score = quality(
                "dummy",
                np.array([[0.0, 0.0], [0.2, 0.0]]),
                np.array([[1.0, 0.0], [1.0, 0.0]]),
            )
        self.assertEqual(score[0, 0], 1)
        self.assertLess(score[0, 1], 1)
        np.testing.assert_array_equal(score[1], 0)

    def test_cluster_mean_keeps_event_weight(self):
        result = bootstrap(np.array([[0.0], [0.0], [3.0]]), ["a", "a", "b"])
        np.testing.assert_allclose(result, [[1.0, 0.0, 3.0]])

    def test_misses_penalized_and_excluded_from_distance(self):
        sim = np.ones((2, 5, 7))
        sim[0, 1, 1] = 0
        sim[0, 1, 3:] = 0
        sim[1, 1, 3] += 0.01
        pred = dict(delta=np.zeros((2, 5, 2, 12)), score=np.zeros((2, 5)))
        result = stats(sim, pred, np.zeros((2, 5, 2)), np.zeros((2, 2, 12)), ["a", "b"])
        self.assertAlmostEqual(result["positive_shift"]["median_mm"], 10)
        self.assertEqual(result["mean_ci95"]["vs_nominal"][0], -1.125)
        self.assertFalse(result["passed"])

    @unittest.skipUnless(
        find_spec("torch") and find_spec("onnx"), "Install training dependencies"
    )
    def test_target_sampling(self):
        import torch

        from experiments.actor.train import sample_order

        mask = torch.arange(100) < 3
        order = sample_order(mask, 0.1)
        self.assertEqual(len(order), 100)
        self.assertEqual(int(mask[order].sum()), 10)
        self.assertEqual(len(order[~mask[order]].unique()), 90)
        self.assertEqual(len(order[mask[order]].unique()), 3)
        with self.assertRaises(ValueError):
            sample_order(mask, 0.01)
