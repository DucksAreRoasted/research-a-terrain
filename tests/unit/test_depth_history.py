import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import warp as wp

from experiments.mapping.pstm_walk_ablation import recorded_walk
from research_a.perception.depth_history import (
    DepthFrame,
    DepthHistory,
    visible_history,
)
from research_a.perception.pstm_batch import DepthBank, prepared_depth
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.simulation.sensors import MOUNT, camera_rays


class CausalDepthTests(unittest.TestCase):
    def test_delay_drop_asynchrony_and_tie_order(self):
        history = DepthHistory(1, window_ticks=100)
        frames = (
            DepthFrame(0, 0, 0, 3, 23, "late"),
            DepthFrame(0, 0, 2, 13, 18, "arrived first"),
            DepthFrame(0, 0, 3, 13, 17, "equal exposure"),
            DepthFrame(0, 0, 4, 57, 72, "future"),
        )
        for frame in reversed(frames):
            self.assertTrue(history.submit(frame))
        self.assertFalse(history.submit(frames[0]))
        for tick, expected in (
            (10, ()),
            (17, (3,)),
            (18, (2, 3)),
            (20, (2, 3)),
            (23, (0, 2, 3)),
            (30, (0, 2, 3)),
            (60, (0, 2, 3)),
            (80, (0, 2, 3, 4)),
            (103, (2, 3, 4)),
            (157, ()),
        ):
            history.advance(tick)
            actual = history.read(0)
            self.assertEqual(tuple(frame.sequence for frame in actual), expected)
            self.assertEqual(
                actual,
                visible_history(
                    frames, environment=0, episode=0, tick=tick, window_ticks=100
                ),
            )

    def test_reset_drops_queued_arrivals_only_for_that_environment(self):
        history = DepthHistory(2, window_ticks=100)
        current = DepthFrame(1, 0, 0, 3, 4, "kept")
        pending = DepthFrame(0, 0, 0, 7, 42, "previous episode")
        for frame in (current, pending):
            history.submit(frame)
        history.advance(20)
        self.assertEqual(history.reset(0), 1)
        self.assertFalse(history.submit(pending))
        after = DepthFrame(0, 1, 0, 23, 35, "new scene")
        self.assertTrue(history.submit(after))
        history.advance(30)
        self.assertFalse(history.read(0))
        self.assertEqual(history.read(1), (current,))
        history.advance(50)
        self.assertEqual(history.read(0), (after,))
        self.assertEqual(history.read(1), (current,))
        self.assertEqual(
            visible_history(
                (current, pending, after),
                environment=1,
                episode=0,
                tick=50,
                window_ticks=100,
            ),
            (current,),
        )

    @unittest.skipUnless(wp.is_cuda_available(), "Requires a CUDA device")
    def test_batched_queries_keep_other_environments_after_reset(self):
        position = np.array([0.0, 0.0, 0.78])
        basis = np.eye(2)
        rotation = np.eye(3)
        rays = camera_rays()
        xy = np.tile(np.array([[[[0.7, 0.0], [0.9, 0.0]]]]), (2, 1, 1, 1))
        for device in ("cpu", "cuda:0"):
            mapper = ShortTerrainMap(100, device=device, register_vertical=False)
            for tick, z in ((3, 0.0), (7, 0.08), (23, 0.04)):
                ranges = (z - position[2] - MOUNT[2]) / rays[..., 2]
                mapper.ingest(
                    organized_points(rays, ranges, MOUNT),
                    position,
                    rotation,
                    basis,
                    tick * 0.002,
                    tick,
                )
            query = DepthBank(prepared_depth(mapper), device)
            history = DepthHistory(2, 100)
            history.submit(DepthFrame(0, 0, 0, 3, 26, 0))
            history.submit(DepthFrame(1, 0, 0, 7, 17, 1))
            history.advance(20)
            result = query.queries(
                [tuple(f.payload for f in history.read(e)) for e in (0, 1)],
                [20, 20],
                xy,
            )
            result.launch()
            before = result.read()
            self.assertFalse(before.valid[0].any())
            np.testing.assert_allclose(before.height[1], 0.08, atol=1e-6)
            np.testing.assert_array_equal(before.age_steps[1], 13)
            history.reset(0)
            history.submit(DepthFrame(0, 1, 0, 23, 27, 2))
            history.advance(30)
            result = query.queries(
                [tuple(f.payload for f in history.read(e)) for e in (0, 1)],
                [30, 30],
                xy,
            )
            result.launch()
            after = result.read()
            np.testing.assert_allclose(after.height[0], 0.04, atol=1e-6)
            np.testing.assert_array_equal(after.age_steps[0], 7)
            np.testing.assert_allclose(after.height[1], before.height[1])
            np.testing.assert_array_equal(after.age_steps[1], 23)


class DepthEdgeRegressions(unittest.TestCase):
    def test_two_physical_replay_regressions(self):
        root = Path(__file__).resolve().parents[1] / "fixtures" / "pstm"
        fixtures = json.loads((root / "edge_regressions.json").read_text())
        rays = camera_rays()
        for tile, expected in fixtures.items():
            with self.subTest(tile=tile):
                path = root / f"{tile}.npz"
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    expected["fixture_sha256"],
                )
                result = recorded_walk(path, "regression", rays)
                for name in ("old", "proposed"):
                    for region, fields in expected[name].items():
                        self.assertEqual(
                            {
                                key: result["conditions"][name][region][key]
                                for key in fields
                            },
                            fields,
                        )
