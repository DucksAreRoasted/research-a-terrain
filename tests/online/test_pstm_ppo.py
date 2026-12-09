"""Check episode boundaries in the independent PPO rollout."""

import unittest
from importlib.util import find_spec

if find_spec("mjlab") and find_spec("torch"):
    import torch

    from research_a.online.staircase import Staircase
    from scripts.online.train_pstm_ppo import (
        GAE_LAMBDA,
        GAMMA,
        OnlineStairDepth,
        advantages,
    )


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class PstmPpoTests(unittest.TestCase):
    def test_gae_does_not_carry_rewards_across_episode_boundaries(self):
        rewards = torch.tensor([[1.0], [2.0], [5.0]])
        ends = torch.tensor([[False], [True], [False]])
        values = torch.zeros_like(rewards)
        result = advantages(rewards, ends, values, torch.tensor([2.0]))
        torch.testing.assert_close(
            result,
            torch.tensor(
                [[1.0 + 2.0 * GAMMA * GAE_LAMBDA], [2.0], [5.0 + 2.0 * GAMMA]]
            ),
        )

    def test_reset_uses_new_capture_without_resetting_the_other_camera(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA for batched depth lookup")
        device = torch.device("cuda:0")
        memory = OnlineStairDepth(Staircase(), 2, device)
        poses = torch.tensor([[-0.6, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0]] * 2, device=device)
        steps = torch.tensor([0, 0], device=device)
        episode = steps.clone()
        initial = memory.features(poses, steps, episode, 0)
        self.assertEqual(initial.shape, (2, 70))
        self.assertTrue(torch.isfinite(initial).all())
        self.assertEqual(memory.frames_rendered, 2)
        other = memory.maps[1]
        steps[1] = 1
        episode[0] += 1
        actual = memory.features(poses, steps, episode, 1)
        self.assertEqual(memory.frames_rendered, 3)
        self.assertIs(memory.maps[1], other)
        self.assertEqual(memory.maps[0].last_step, 1)
        self.assertEqual(memory.maps[1].last_step, 0)
        torch.testing.assert_close(actual[1], initial[1])
