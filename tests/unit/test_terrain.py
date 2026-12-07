import unittest

import numpy as np
import warp as wp

from research_a.terrain_query.query import GRID, Terrain


class TestTerrain(unittest.TestCase):
    def setUp(self):
        x, y = GRID.transpose(2, 0, 1)
        self.z = 0.2 * x - 0.3 * y + 0.1 * x * y
        self.mask = np.ones(x.shape, bool)
        self.m = Terrain(self.z, self.mask, track_height=True)

    def test_fixed_and_rotated(self):
        p = self.m.query_pelvis()
        self.assertEqual(p.height.shape, (7, 5))
        np.testing.assert_allclose(p.xy[[0, -1], [0, -1]], [[-0.3, -0.4], [0.9, 0.4]])
        feet = self.m.query_feet([[0, 0], [0, 0]], [0, np.pi / 2])
        self.assertEqual(feet.height.shape, (2, 5, 3))
        np.testing.assert_allclose(feet.xy[:, 4, 2], [[0.1, 0.04], [-0.04, 0.1]])
        np.testing.assert_array_equal(self.m.query(GRID).height, self.z.astype("f"))

    def test_gradient(self):
        x, y = -0.315, 0.127
        np.testing.assert_allclose(
            self.m.gradient([x, y]), [0.2 + 0.1 * y, -0.3 + 0.1 * x], atol=1e-6
        )
        self.assertFalse(self.m.z.grad.numpy().any())
        self.assertTrue(np.isnan(self.m.gradient([[0, 0], [5, 5]])).all())

    def test_patch_backprop(self):
        center = wp.array(
            [[0.111, -0.013]], dtype=wp.vec2, requires_grad=True, device="cpu"
        )
        yaw = wp.array([0.37], dtype=float, requires_grad=True, device="cpu")
        with wp.Tape() as tape:
            h, ok = self.m.query_patch_wp(center, yaw)
        self.assertTrue(ok.numpy().all())
        weights = np.zeros(49, "f")
        weights[-1] = 1
        tape.backward(grads={h: wp.array(weights, device="cpu")})
        p = self.m.query_patch(center.numpy(), yaw=yaw.numpy())
        np.testing.assert_allclose(h.numpy(), p.height.ravel(), atol=1e-7)
        x, y = p.xy[0, -1, -1]
        dx, dy = p.xy[0, -1, -1] - center.numpy()[0]
        gx, gy = 0.2 + 0.1 * y, -0.3 + 0.1 * x
        np.testing.assert_allclose(center.grad.numpy()[0], [gx, gy], atol=1e-6)
        np.testing.assert_allclose(yaw.grad.numpy(), [-dy * gx + dx * gy], atol=1e-6)
        self.assertAlmostEqual(float(self.m.z.grad.numpy().sum()), 1, places=6)

    def test_holes_and_age(self):
        z = np.zeros_like(self.z)
        z[41:] = 0.15
        self.mask[39, 40] = False
        age = np.zeros(z.shape, int)
        age[40, 41] = 82
        m = Terrain(z, self.mask, age / 1000, age)
        q = m.query(
            [[0, 0.01], [0.01, 0.01], [-0.01, 0.01], [np.nan, 0], [2, 0], [0, 0]]
        )
        np.testing.assert_array_equal(q.valid, [True, False, False, False, False, True])
        np.testing.assert_array_equal(q.age_steps, [82, -1, -1, -1, -1, 0])
        self.assertAlmostEqual(q.uncertainty_m[0], 0.082)
        self.assertTrue(np.isnan(q.height[~q.valid]).all())
