from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("torch"), "Install training dependencies")
class MultistepTests(TestCase):
    def test_geometry_and_integration(self):
        import torch
        from scipy.spatial.transform import Rotation

        from experiments.world_model.rollout_frozen import soles
        from research_a.models.rollout import Geometry, advance, unpack
        from research_a.models.world_model import WorldModelIO, integrate_state

        io = WorldModelIO()
        names = [f"validation_r05_c{i:02}" for i in range(6)]
        geo = Geometry(io.terrain, names, "cpu", torch.float64)
        rng = np.random.default_rng(108)
        n = 72
        tile = np.arange(n) % 6
        state = rng.normal(0, 0.15, (n, 71))
        state[:, 0] = rng.uniform(0.5, 6.8, n)
        state[:, 2] = 0.75
        state[:, 3:7] = Rotation.from_rotvec(rng.normal(0, 0.2, (n, 3))).as_quat(
            scalar_first=True
        )
        d = rng.normal(0, 0.01, (n, 70))
        d[0] = 0
        delta = torch.tensor(d, requires_grad=True)
        s = advance(unpack(torch.tensor(state)), delta)
        expected = integrate_state(state, d)
        for a, b in zip(s, unpack(torch.tensor(expected)), strict=True):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=0)
        cmd = rng.normal(size=(n, 58))
        x = geo.features(s, torch.tensor(tile), torch.tensor(cmd))
        ref = io.build_input(
            expected, cmd[:, :29], cmd[:, 29:], np.array(names)[tile], np.ones(n, bool)
        )
        np.testing.assert_allclose(x.detach().numpy(), ref, atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            geo.feet(s)[0].detach().numpy(),
            soles(io.terrain, expected),
            atol=1e-10,
            rtol=0,
        )
        x.square().mean().backward()
        self.assertTrue(torch.isfinite(delta.grad).all())
        self.assertGreater(float(delta.grad[:, 12:24].abs().sum()), 0)

    def test_no_future_state_or_map_input(self):
        import torch

        from experiments.world_model.train_multistep import objective
        from research_a.models.one_step import DynamicsMLP
        from research_a.models.rollout import Geometry, unpack
        from research_a.models.world_model import WorldModelIO

        io = WorldModelIO()
        geo = Geometry(io.terrain, ["train_r00_c00"], "cpu")
        state = torch.zeros(3, 71)
        state[:, 2:4] = torch.tensor([0.75, 1.0])
        s = unpack(state)
        tile = torch.zeros(3, dtype=torch.long)
        x = geo.features(s, tile, torch.zeros(3, 58))
        b = {
            "x": x,
            "s": s,
            "target": tuple(v.clone() for v in s),
            "tile": tile,
            "geo": geo,
            "feet": geo.feet(s)[0],
            "y": torch.zeros(3, 72),
        }
        model = DynamicsMLP()
        ids = torch.tensor([0])
        loss = objective(model, b, ids, 3)
        x[1:, :70] = float("nan")
        x[1:, 128:] = float("nan")
        state[1:] = float("nan")
        again = objective(model, b, ids, 3)
        torch.testing.assert_close(loss, again)
        again.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
