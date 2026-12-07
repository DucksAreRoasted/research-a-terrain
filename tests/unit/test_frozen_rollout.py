from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("torch"), "Install training dependencies")
class FrozenTests(TestCase):
    def test_windows_stop_on_shared_step_reset_and_episode(self):
        from experiments.world_model.rollout_frozen import lengths

        n = lengths(
            np.array(list("aaaaabb")),
            np.array([0, 1, 2, 3, 5, 0, 1]),
            np.array([0, 0, 1, 0, 0, 0, 0], bool),
        )
        np.testing.assert_array_equal(n, [2, 1, 0, 1, 1, 2, 1])

    def test_first_event_not_later_repeats(self):
        from experiments.world_model.report_frozen import event_timing

        a = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]], bool)
        p = np.array([[0, 0, 1], [1, 0, 0], [1, 0, 0]], bool)
        r = event_timing(a, p)
        self.assertEqual(r["event_in_window"]["fn"], 1)
        self.assertEqual(r["event_in_window"]["fp"], 1)
        self.assertEqual(r["signed_mean_ms"], 20)
