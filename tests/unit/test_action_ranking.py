import unittest

import numpy as np

from experiments.world_model.action_branches import H, K, candidates
from experiments.world_model.action_ranking import metrics, rewards, summarize


class ActionRankingTest(unittest.TestCase):
    def test_directions(self):
        ctrl = np.zeros((H, 29))
        ctrl[1, 0] = 1.1
        a = candidates(ctrl, np.tile([-1.0, 1.0], (29, 1)), np.random.default_rng(9))
        np.testing.assert_array_equal(a[0], ctrl)
        np.testing.assert_array_equal(a[1:K, 0], a[K:, 0])
        np.testing.assert_array_equal(
            a[1:K, 1:], np.broadcast_to(ctrl[1:], a[1:K, 1:].shape)
        )
        np.testing.assert_array_equal(a[:, 1, 0], 1.1)
        np.testing.assert_array_equal(a[:, :, 12:], 0)
        np.testing.assert_allclose(a[1:K:2, 0], -a[2:K:2, 0])
        np.testing.assert_allclose(np.sqrt((a[1:9, 0, :12] ** 2).mean(1)), 0.02)

    def test_rank_and_equal_episode_weight(self):
        truth = np.tile([1.0, 2.0, 3.0], (3, 1))
        pred = truth.copy()
        pred[2] *= -1
        v = metrics(pred, truth)
        np.testing.assert_allclose(v["rho"], [1, 1, -1])
        np.testing.assert_allclose(v["normalized_regret"], [0, 0, 1])
        self.assertAlmostEqual(
            summarize(v, np.array([1, 1, 2]), np.ones(3, bool), False)["rho"], 0
        )

    def test_reward_absorbing_failure(self):
        a = np.zeros((1, 1, 3, 13))
        a[..., 3] = 1
        a[..., 2] = [0.8, 0.4, 0.8]
        a[..., 0] = np.arange(1, 4) * 0.011
        a[..., 7] = 0.55
        ret, failed, _, _ = rewards(a, np.zeros((1, 71)))
        np.testing.assert_allclose(ret[0, 0], [1, 0, -1], atol=1e-12)
        np.testing.assert_array_equal(failed[0, 0], [False, True, True])
