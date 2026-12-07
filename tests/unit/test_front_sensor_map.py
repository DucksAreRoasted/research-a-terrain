import unittest

import numpy as np

from research_a.perception.observations import (
    PELVIS_GRID,
    FrontSensorMap,
    TerrainWindows,
    front_sensor_pixels,
)
from research_a.simulation.sensors import MOUNT, camera_rays


class FrontSensorMapTest(unittest.TestCase):
    def test_algorithm_grids_use_full_frame_and_retain_rear_history(self):
        windows = TerrainWindows(100)
        pixels = front_sensor_pixels()
        rays = camera_rays()
        floor = MOUNT + rays * ((-0.755 - MOUNT[2]) / rays[..., 2])[..., None]
        frame = floor.copy()
        frame[pixels] = np.nan  # Valid dense observations outside the 35 ablation beams.
        # Translate until one previously observed return sits at a rear query point.
        beam = floor[55, 60]
        displacement = beam[:2] - PELVIS_GRID[0, 2]
        centers = np.array([[0., 0.11], [0., -0.11]])
        for step, xy in [(0, np.zeros(2)), (25, displacement), (101, displacement)]:
            pos = np.r_[xy, 0.755]
            args = (pos, centers + xy, step / 50, step, np.eye(3), np.eye(2))
            a = windows.sample_at_centers(frame, *args)
            self.assertEqual(a["grid_origin_z"], a["front_origin_z"])
            self.assertTrue(a["pelvis_grid_valid"].any())
            if step == 25:
                self.assertEqual(a["pelvis_grid_age_steps"][0, 2], 25)
            else:
                self.assertFalse(a["pelvis_grid_valid"][0, 2])
        with self.assertRaises(ValueError):
            FrontSensorMap(100).sample(floor, pos, np.eye(3), np.eye(2), centers, None, 0, 0)
