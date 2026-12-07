"""Offline replay contracts, independent of the six recorded trajectories."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from research_a.replay.buffer import Episode, ReplayBuffer
from research_a.terrain_query.truth import TerrainQuery


def make_episode(length, tail=0):
    n = length + int(tail > 0)
    state = np.zeros((n + 1, 71))
    state[:, 0] = np.arange(n + 1)
    state[:, 2] = 0.755
    state[:, 3] = 1.0
    return Episode(
        "test_r09_c03",
        "lost upright posture",
        np.array([0.55, 0.0, 0.0]),
        state,
        np.arange(n * 29).reshape(n, 29).astype(float),
        np.zeros((n + 1, 2), bool),
        np.zeros((n + 1, 2)),
        tail,
    )


class BufferTest(unittest.TestCase):
    def test_tail(self):
        b = ReplayBuffer([make_episode(3, 7), make_episode(2)])
        self.assertEqual(len(b), 5)
        self.assertFalse(b.get(0, 0)["has_prev"])
        self.assertFalse(b.get(0, 2)["done"])
        self.assertTrue(b.get(0, 2)["end_of_full_steps"])
        with self.assertRaises(IndexError):
            b.get(0, 3)
        tail = b.get(0, 3, include_tail=True)
        self.assertEqual(tail["dt"], 0.014)
        self.assertTrue(tail["terminated"])
        self.assertTrue(b.get(1, 1)["done"])
        self.assertFalse(b.get(1, 0)["has_prev"])

    def test_windows(self):
        b = ReplayBuffer([make_episode(2, 3), make_episode(4), make_episode(2)])
        x = b.sample(5, 4, rng=8)
        np.testing.assert_array_equal(x["episode_id"], 1)
        np.testing.assert_array_equal(x["step"], np.tile(np.arange(4), (5, 1)))
        np.testing.assert_array_equal(x["state"][:, 1:], x["next_state"][:, :-1])
        np.testing.assert_array_equal(x["action"][:, :-1], x["prev_action"][:, 1:])
        with self.assertRaises(ValueError):
            b.sample(1, 5)

    def test_save(self):
        b = ReplayBuffer([make_episode(5, 1)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "buffer.npz"
            b.save(path)
            with np.load(path, allow_pickle=False) as data:
                self.assertTrue(all(data[k].ndim <= 2 for k in data.files))
            restored = ReplayBuffer.load(path)
            for k, v in b.get(0, 4).items():
                np.testing.assert_array_equal(restored.get(0, 4)[k], v)

    def test_query(self):
        s = make_episode(1).state[0]
        q = TerrainQuery()
        result = q.query(["test_r09_c05", "test_r09_c03"], np.stack([s, s]))
        self.assertEqual(result["feet"].shape, (2, 2, 5, 3))
        self.assertEqual(result["pelvis"].shape, (2, 7, 5))
        np.testing.assert_array_equal(
            result["valid"][:, 1:6], [[False] * 5, [True] * 5]
        )
        np.testing.assert_allclose(result["height"][:, 0], -0.755)
        np.testing.assert_allclose(result["xy_world"][0, 1], [-0.30, -0.40])
        np.testing.assert_allclose(result["xy_world"][0, 35], [0.90, 0.40])
        single = q.query("test_r09_c03", s[:36])
        np.testing.assert_allclose(
            single["height"], result["height"][1], equal_nan=True
        )
