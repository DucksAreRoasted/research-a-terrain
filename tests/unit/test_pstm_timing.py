import unittest

import numpy as np

from research_a.perception.short_map import ShortTerrainMap
from research_a.simulation.sensors import MOUNT, camera_rays


class ShortMapTimingTests(unittest.TestCase):
    def test_fixed_datum_query_filters_future_and_expires_between_exposures(self):
        rays = camera_rays()
        pose = np.array([0.0, 0.0, 0.78])
        xy = np.array([[[0.7, 0.0], [0.9, 0.0]]])
        mapper = ShortTerrainMap(49, register_vertical=False)

        def add_plane(z, step):
            ranges = (z - pose[2] - MOUNT[2]) / rays[..., 2]
            mapper.ingest(
                MOUNT + rays * ranges[..., None],
                pose,
                np.eye(3),
                np.eye(2),
                step / 50,
                step,
            )

        empty = mapper.query_layers(xy, at=(0.0, 0))
        self.assertFalse(empty.valid.any())
        add_plane(0.0, 0)
        before = mapper.query_layers(xy, at=(0.04, 2))
        self.assertTrue(before.valid.all())
        np.testing.assert_array_equal(before.age_steps, 2)
        add_plane(0.08, 5)
        repeated = mapper.query_layers(xy, at=(0.04, 2))
        np.testing.assert_array_equal(before.height, repeated.height)
        np.testing.assert_array_equal(before.age_steps, repeated.age_steps)
        at_last_exposure = mapper.query_layers(xy, at=(0.10, 5))
        np.testing.assert_allclose(at_last_exposure.height, 0.08, atol=1e-6)
        last = mapper.query_layers(xy, at=(1.08, 54))
        np.testing.assert_array_equal(last.age_steps, 49)
        height, age = mapper.query_height(xy, at=(1.08, 54))
        np.testing.assert_array_equal(height, last.height)
        np.testing.assert_array_equal(age, last.age_s)
        short, age = mapper.query_height(xy, at=(1.08, 54), max_age_steps=24)
        self.assertTrue(np.isnan(short).all())
        self.assertTrue(np.isnan(age).all())
        with self.assertRaises(ValueError):
            mapper.query_height(xy, at=(1.08, 54), max_age_steps=75)
        expired = mapper.query_layers(xy, at=(1.10, 55))
        self.assertFalse(expired.valid.any())
        np.testing.assert_array_equal(expired.age_steps, -1)
