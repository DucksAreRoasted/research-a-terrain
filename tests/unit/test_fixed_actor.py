import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(
    find_spec("torch") and find_spec("onnx"), "Install training dependencies"
)
class FixedActorTest(unittest.TestCase):
    def test_guard_and_age(self):
        import torch

        from research_a.models.fixed_actor import sample

        maps = torch.zeros((1, 121, 81, 4))
        maps[..., 0] = -0.75
        maps[..., 1] = 1
        maps[0, 41, 40, 0] = -0.6
        maps[0, 42, 40, 3] = 99
        points = torch.tensor([[[0.0, 0.0], [0.01, 0.0], [0.04, 0.0], [2.0, 0.0]]])
        f = sample(maps, points, torch.zeros(1), 2)
        np.testing.assert_array_equal(f[0, :, 1].numpy(), [1, 0, 0, 0])
        self.assertTrue(torch.isfinite(f).all())

    def test_reference_controller_and_zero_residual(self):
        import torch

        from experiments.actor.train import verify
        from research_a.models.fixed_actor import Controller, FixedActor, action
        from research_a.models.world_model import WorldModelIO

        ctrl = Controller(WorldModelIO().terrain.model)
        verify(ctrl)
        obs = torch.zeros((4, 103))
        torch.testing.assert_close(
            action(ctrl, FixedActor(), obs, torch.randn(4, 261, 4)), ctrl(obs)
        )

    def test_differentiable_reward(self):
        import torch

        from experiments.world_model.action_ranking import rewards
        from experiments.world_model.return_gradient import reward
        from research_a.models.rollout import unpack

        rng = np.random.default_rng(17)
        state = rng.normal(size=(20, 71))
        state[:, 2] = 0.75
        state[:, 3:7] /= np.linalg.norm(state[:, 3:7], axis=1, keepdims=True)
        s = unpack(torch.tensor(state))
        a, b = reward(s, s, torch.zeros(len(state), dtype=torch.bool))
        ref, fail, _, _ = rewards(
            np.c_[state[:, :7], state[:, 36:42]][:, None, None, :], state
        )
        np.testing.assert_allclose(a.numpy(), ref.ravel(), atol=1e-10)
        np.testing.assert_array_equal(b.numpy(), fail.ravel())
