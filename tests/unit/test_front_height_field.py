"""Regression tests for the grid orientation, missing data and reverse-mode gradients."""

import unittest

import numpy as np
import warp as wp

from research_a.terrain_query.interpolation import (
    front_centers,
    sample_front_height,
    sample_front_height_wp,
)


class FrontHeightFieldTest(unittest.TestCase):
    def test_nonzero_weights_and_boundaries(self):
        grid = front_centers()
        x, y = grid.transpose(2, 0, 1)
        height = (x + y).astype("f")
        valid = np.ones(height.shape, bool)
        valid[8, 9] = False
        height[31, 30] = np.nan
        # Even a steep or isolated measured knot retains its own exact observed value.
        h, ok = sample_front_height(height, valid, grid, max_jump_m=0.0)
        np.testing.assert_array_equal(ok, valid & np.isfinite(height))
        np.testing.assert_array_equal(h[ok], height[ok])
        # A missing off-line corner must not erase the opposite, measured edge.
        midpoint = (grid[7, 8] + grid[7, 9]) / 2
        h, ok = sample_front_height(
            height, valid, [midpoint, midpoint + [0.002, 0]], max_jump_m=None
        )
        np.testing.assert_array_equal(ok, [True, False])
        self.assertAlmostEqual(h[0], midpoint.sum(), places=6)
        self.assertTrue(np.isnan(h[1]))
        h, ok = sample_front_height(
            height, valid, [[0.0, 0.0], [3.0, 0.0], [np.nan, 0.0], [0.5, 1.499]]
        )
        self.assertFalse(ok.any())
        self.assertTrue(np.isnan(h).all())

    def test_drop_and_hole(self):
        grid = front_centers()
        z = np.where(grid[..., 0] < 1, 0, 0.15).astype("f")
        v = np.ones(z.shape, bool)
        h, ok = sample_front_height(z, v, [[1.0, 0.0]], max_jump_m=None)
        self.assertTrue(ok[0])
        self.assertAlmostEqual(h[0], 0.075, places=6)
        h, ok = sample_front_height(z, v, [[1.0, 0.0]])
        self.assertFalse(ok[0])
        self.assertTrue(np.isnan(h[0]))
        v[19, 29] = False
        h, ok = sample_front_height(z, v, [[1.0, 0.0]], max_jump_m=None)
        self.assertFalse(ok[0])

    def test_gradients_for_coordinates_and_heights(self):
        grid = front_centers()
        x, y = grid.transpose(2, 0, 1)
        z = (0.07 * x - 0.025 * y + 0.042 * x * y).astype("f")
        mask = np.ones(z.shape, bool)
        q = np.array([[0.34, 0.19]], dtype="f")
        wz = wp.array(z, dtype=wp.float32, device="cpu", requires_grad=True)
        wm = wp.array(mask, dtype=wp.bool, device="cpu")
        wq = wp.array(q, dtype=wp.vec2, device="cpu", requires_grad=True)
        with wp.Tape() as tape:
            h, ok = sample_front_height_wp(wz, wm, wq)
        tape.backward(loss=h)
        self.assertTrue(ok.numpy()[0])
        xx, yy = q[0]
        self.assertAlmostEqual(
            h.numpy()[0], 0.07 * xx - 0.025 * yy + 0.042 * xx * yy, places=6
        )
        np.testing.assert_allclose(
            wq.grad.numpy()[0], [0.07 + 0.042 * yy, -0.025 + 0.042 * xx], atol=1e-6
        )
        eps = 0.0005
        for axis in range(2):
            dq = np.eye(2)[axis] * eps
            plus, _ = sample_front_height(z, mask, q + dq)
            minus, _ = sample_front_height(z, mask, q - dq)
            self.assertAlmostEqual(
                wq.grad.numpy()[0, axis], float((plus - minus)[0] / (2 * eps)), places=5
            )
        grads = wz.grad.numpy()
        self.assertEqual(np.count_nonzero(grads), 4)
        np.testing.assert_allclose(
            grads[6:8, 33:35], [[0.49, 0.21], [0.21, 0.09]], atol=1e-6
        )
        dz = np.zeros_like(z)
        dz[6, 33] = eps
        plus, _ = sample_front_height(z + dz, mask, q)
        minus, _ = sample_front_height(z - dz, mask, q)
        self.assertAlmostEqual(
            float((plus - minus)[0] / (2 * eps)), grads[6, 33], places=5
        )


if __name__ == "__main__":
    unittest.main()
