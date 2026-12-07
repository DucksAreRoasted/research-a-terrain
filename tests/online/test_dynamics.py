"""Regression against MuJoCo FK and the original CPU state codec."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("mjlab") and find_spec("torch"):
    import mujoco
    import torch

    from research_a.models.one_step import DynamicsMLP
    from research_a.models.rollout import advance, unpack
    from research_a.models.world_model import compute_state_delta, encode_state
    from research_a.online.dynamics import FlatGeometry, deltas, objective
    from research_a.online.env import flat_model


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class DynamicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = flat_model()
        cls.geo = FlatGeometry(cls.model, "cpu")
        rng = np.random.default_rng(92)
        x = rng.normal(size=(4, 9, 71))
        x[:, :, 3:7] /= np.linalg.norm(x[:, :, 3:7], axis=2, keepdims=True)
        cls.state = torch.tensor(x, dtype=torch.float32)

    def test_codec(self):
        x = self.state
        d = deltas(x)
        expected = compute_state_delta(x[:, :-1].numpy(), x[:, 1:].numpy())
        np.testing.assert_allclose(d.numpy(), expected, atol=3e-6)
        actual = advance(unpack(x[:, 0]), d[:, 0])
        for a, b in zip(actual, unpack(x[:, 1]), strict=True):
            torch.testing.assert_close(a, b, atol=5e-6, rtol=1e-5)
        flipped = x.clone()
        flipped[:, 1::2, 3:7] *= -1
        torch.testing.assert_close(deltas(flipped), d)

    def test_flat_fk_and_features(self):
        model = self.model
        data = mujoco.MjData(model)
        x = self.state[:, 0]
        feet, _ = self.geo.feet(unpack(x))
        for i, row in enumerate(x):
            data.qpos[:] = row[:36].numpy()
            mujoco.mj_forward(model, data)
            for j, side in enumerate(("left", "right")):
                body = data.body(side + "_ankle_roll_link")
                ref = body.xpos + body.xmat.reshape(3, 3) @ [0.04, 0, -0.035]
                np.testing.assert_allclose(feet[i, j].numpy(), ref, atol=1e-6)
        cmd = torch.randn(4, 29)
        features = self.geo.features(unpack(x), cmd, -cmd)
        self.assertEqual(features.shape, (4, 264))
        np.testing.assert_allclose(
            features[:, :70].numpy(), encode_state(x.numpy()), atol=2e-6
        )
        torch.testing.assert_close(features[:, 70:128], torch.cat((cmd, -cmd), 1))
        torch.testing.assert_close(features[:, 164:166], feet[:, :, 2])
        self.assertTrue((features[:, 196:] == 1).all())

    def test_open_loop_and_action_gradient(self):
        net = DynamicsMLP((32, 32)).requires_grad_(False)
        batch = {
            "state": self.state.clone(),
            "target": torch.randn(4, 8, 29, requires_grad=True),
            "previous": torch.randn(4, 8, 29),
            "next_contact": torch.zeros(4, 8, 2),
        }
        loss, _, _, pred, final = objective(net, self.geo, batch)
        batch["state"][:, 1:, 7:] += 3
        batch["previous"][:, 1:] += 3
        changed, _, _, other, _ = objective(net, self.geo, batch)
        torch.testing.assert_close(pred, other, rtol=0, atol=0)
        self.assertNotEqual(loss.item(), changed.item())
        final[0].sum().backward()
        grad = batch["target"].grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.abs().sum((0, 2)) > 0).all())
        self.assertTrue(all(p.grad is None for p in net.parameters()))
