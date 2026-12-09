"""Stair episode credit and axis rewards use the same physical course."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("mjlab") and find_spec("torch"):
    import torch

    from research_a.models.rollout import unpack
    from research_a.online.actions import JointTargets
    from research_a.online.env import flat_model
    from research_a.online.policy import Mirror
    from research_a.online.staircase import (
        Staircase,
        StaircaseG1,
        TreadProgress,
        steering,
    )
    from research_a.perception.observations import PELVIS_GRID
    from scripts.online.train_staircase import (
        mirrored_starts,
        project_terrain_mirror,
        task_reward,
    )


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class StaircaseTests(unittest.TestCase):
    def test_staggered_reset_batches_keep_lateral_and_heading_pairs(self):
        generator = torch.Generator().manual_seed(3)
        pending = torch.empty((0, 3))
        draws = []
        for count in (3, 2, 1):
            batch, pending = mirrored_starts(count, pending, generator, Staircase())
            self.assertEqual(len(batch), count)
            draws.append(batch)
        self.assertEqual(len(pending), 0)
        starts = torch.cat(draws)
        torch.testing.assert_close(
            starts[::2], starts[1::2] * torch.tensor([1, -1, -1])
        )

    def test_projected_terrain_residual_maps_mirrored_heights_to_mirrored_actions(self):
        mirror = Mirror(JointTargets(flat_model(), "cpu"))
        grid_shape = (2, *PELVIS_GRID.shape[:2])
        feature = torch.randn(8, *grid_shape)
        layer = torch.nn.Linear(feature[0].numel(), 29)
        project_terrain_mirror(layer, mirror)
        torch.testing.assert_close(
            layer(feature.flip(-1).flatten(1)), mirror.action(layer(feature.flatten(1)))
        )

    def test_steering_corrects_world_drift_through_body_commands(self):
        raw = torch.zeros(4, 71)
        raw[:, 3] = 1
        raw[:, 1] = torch.tensor([0.0, 0.2, -0.2, 0.0])
        raw[-1, [3, 6]] = torch.tensor([0.92387953, 0.38268343])
        nominal = torch.tensor([[0.45, 0.0, 0.0]]).expand(4, 3)
        cmd = steering(
            unpack(raw), nominal, lateral_gain=0.6, yaw_gain=0.35, lateral_limit=0.10
        )
        torch.testing.assert_close(cmd[:, 0], nominal[:, 0])
        torch.testing.assert_close(cmd[:, 1], torch.tensor([0.0, -0.1, 0.1, -0.1]))
        self.assertAlmostEqual(cmd[-1, 2].item(), -0.35 * torch.pi / 4)

    def test_physics_marks_side_exit_separately_from_a_fall(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA for MuJoCo Warp")
        terrain = Staircase()
        env = StaircaseG1(2, terrain, {"tgi_pose": True})
        env.qpos[1, 1] = terrain.half_width + 0.05
        _, _, fallen, done, _, _ = env.step(env.qpos.new_zeros(2, 29))
        self.assertEqual(env.lateral_exit.tolist(), [False, True])
        self.assertFalse(fallen.any())
        self.assertFalse(done.any())

    def test_treads_require_continuous_load_and_order_before_termination(self):
        progress = TreadProgress(2, 2, "cpu")
        load = torch.zeros((2, 2, 2))
        active = torch.tensor([True, True])
        load[:, 0, 1] = 35
        for _ in range(3):
            progress.record(load, active)
        self.assertEqual(progress.ordered.tolist(), [0, 0])
        self.assertEqual(progress.touched.tolist(), [[False, True]] * 2)
        load.zero_()
        load[:, 1, 0] = 40
        for _ in range(2):
            progress.record(load, active)
        self.assertEqual(progress.ordered.tolist(), [0, 0])
        active[1] = False
        progress.record(load, active)
        self.assertEqual(progress.ordered.tolist(), [1, 0])
        load.zero_()
        load[:, 0, 1] = 40
        for _ in range(3):
            progress.record(load, active)
        self.assertEqual(progress.ordered.tolist(), [2, 0])
        progress.reset(torch.tensor([0]))
        self.assertEqual(progress.touched.tolist(), [[False, False], [False, True]])
        self.assertEqual(progress.ordered.tolist(), [0, 0])

    def test_alignment_reward_prefers_course_and_stops_outside(self):
        terrain = Staircase()
        geo = SimpleNamespace(terrain=terrain)
        raw = torch.zeros(4, 71)
        raw[:, 2:4] = torch.tensor([0.80, 1.0])
        raw[:, 36:38] = torch.tensor(
            [[0.45, 0.0], [0.36, 0.27], [0.45, 0.0], [0.45, 0.0]]
        )
        raw[2, [3, 6]] = torch.tensor([0.89442719, 0.44721360])
        raw[3, 1] = terrain.half_width + 0.01
        state = unpack(raw)
        command = torch.tensor([[0.45, 0, 0]]).expand(4, 3)
        target = torch.zeros(4, 29)
        reward, valid = task_reward(
            geo,
            state,
            state,
            command,
            torch.zeros(4, 2, 3),
            torch.zeros(4, 2),
            target,
            target,
        )
        self.assertTrue((reward[0] > reward[1:]).all())
        self.assertTrue((valid[:3] > 0.99).all())
        self.assertEqual(valid[3], 0)
