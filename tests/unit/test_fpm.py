import unittest

import numpy as np

from research_a.replay.fpm import labels, touchdowns


class TestFPM(unittest.TestCase):
    def setUp(self):
        self.load = np.zeros((137, 2))
        self.load[:10] = 40
        self.load[50:61, 0] = 35
        self.load[103:115, 0] = 40
        self.load[130:, 1] = 50  # insufficient evidence before termination
        self.pose = np.zeros((137, 7))
        self.pose[:, 3] = 1
        self.feet = np.zeros((137, 2, 3))

    def test_strict_future_and_tail(self):
        a = labels(self.load, self.pose, self.feet, terminated=True)
        self.assertEqual(a["valid"].shape, (13, 2))
        np.testing.assert_array_equal(
            a["next_tick"][:, 0], [50] * 5 + [103] * 6 + [-1] * 2
        )
        self.assertTrue(a["terminated"][:, 1].all())
        self.assertFalse(a["truncated"].any())
        b = labels(self.load * 0, self.pose, self.feet, terminated=False)
        self.assertTrue(b["truncated"].all())
        self.assertTrue(b["no_event"].all())
        self.assertFalse(b["valid"].any())

    def test_current_heading_and_unclipped_target(self):
        self.pose[0, :2] = [1, 2]
        self.pose[0, [3, 6]] = np.sqrt(0.5)
        self.feet[50, 0, :2] = [1.2, 2.4]
        a = labels(self.load, self.pose, self.feet, terminated=False)
        np.testing.assert_allclose(a["xy"][0, 0], [0.4, -0.2])
        self.assertTrue(a["valid"][0, 0])
        self.assertTrue(a["out_of_domain"][1, 0])
        np.testing.assert_allclose(a["xy"][1, 0], [1.2, 2.4])
        self.assertFalse(a["valid"][1, 0])

    def test_debounce(self):
        self.load[55, 0] = 0
        self.load[85, 0] = 40  # isolated spike also breaks the next swing
        np.testing.assert_array_equal(touchdowns(self.load)[0], [50])
