"""Analytic cases independent of the six replay episodes."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from research_a.models.world_model import (
    WorldModelIO,
    compute_state_delta,
    decode_output,
    encode_state,
    encode_target,
    integrate_state,
)


def state(yaw=0.0):
    s = np.zeros(71)
    s[2] = 0.755
    s[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    return s


class WorldModelTest(unittest.TestCase):
    def test_motion_in_rotated_frame(self):
        a = state(np.pi / 2)
        b = state(np.pi)
        b[1] = 0.12
        b[37] = 0.26
        a[39] = 1.0
        b[40] = -1.0  # same world angular velocity as a
        b[7] = 0.18
        b[42] = 0.5
        target = np.zeros(70)
        target[[0, 5, 6, 12, 41]] = [0.12, np.pi / 2, 0.26, 0.18, 0.5]
        np.testing.assert_allclose(compute_state_delta(a, b), target, atol=1e-14)
        np.testing.assert_allclose(integrate_state(a, target), b, atol=1e-14)
        b[3:7] *= -1
        np.testing.assert_allclose(compute_state_delta(a, b), target, atol=1e-14)

    def test_roll_pitch_and_velocity(self):
        s = state()
        r = Rotation.from_euler("xyz", [0.23, -0.35, 1.52])
        s[3:7] = r.as_quat(scalar_first=True)
        s[36:39] = r.apply([1, 2, 3])
        out = encode_state(s)
        tilt = Rotation.from_euler("xyz", [0.23, -0.35, 0.0]).as_matrix()
        np.testing.assert_allclose(out[:6], tilt.T[:2].flatten(), atol=1e-12)
        np.testing.assert_allclose(out[6:9], [1, 2, 3], atol=1e-12)

    def test_binary_target_vs_logits(self):
        s = state()
        y = encode_target(s, s, [True, False])
        np.testing.assert_array_equal(y[70:], [1, 0])
        out, prob = decode_output(s, np.r_[np.zeros(70), 0.0, np.log(3)])
        np.testing.assert_allclose(out, s)
        np.testing.assert_allclose(prob, [0.5, 0.75])
        with self.assertRaises(ValueError):
            encode_target(s, s, [0.5, 1])

    def test_shapes_sole_and_mask(self):
        io = WorldModelIO()
        s = state()
        a = np.zeros(29)
        x = io.build_input(s, a, a, "test_r09_c03", False)
        np.testing.assert_array_equal(x[99:128], io.initial_target)
        self.assertEqual(x.shape, (264,))
        self.assertAlmostEqual(x[128], s[2])
        np.testing.assert_allclose(x[129:164], -s[2])
        # Feet flat on the start platform, box half-thickness = 8 mm.
        box = io.terrain.query("test_r09_c03", s)["foot_centers_world"]
        np.testing.assert_allclose(x[164:166], box[:, 2] - 0.008)
        np.testing.assert_allclose(x[166:196], -np.repeat(x[164:166], 15))
        s[0] = 100.0
        x = io.build_input(s, a, a, "test_r09_c03", True)
        np.testing.assert_array_equal(x[128:], 0.0)
        with self.assertRaises(ValueError):
            io.encode_batch({"dt": 0.014})

    def test_sequence_prefix(self):
        io = WorldModelIO()
        s = np.tile(state(), (2, 3, 1)).astype("f")
        a = np.zeros((2, 3, 29), "f")
        x, y = io.encode_batch(
            {
                "state": s,
                "action": a,
                "prev_action": a,
                "has_prev": np.ones((2, 3), bool),
                "terrain_id": "test_r09_c01",
                "dt": 0.02,
                "next_state": s,
                "next_contact": np.zeros((2, 3, 2)),
            }
        )
        self.assertEqual(x.shape, (2, 3, 264))
        self.assertEqual(y.shape, (2, 3, 72))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(decode_output(s, y)[0], s, atol=1e-6)
