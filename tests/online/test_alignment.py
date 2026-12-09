"""Five-frame TGI alignment and optional force supervision."""

import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from research_a.online.collector import ColdActor
    from research_a.online.dynamics import ForceDynamics
    from research_a.online.normalization import HistoryNorm, NormalizedCritic
    from research_a.online.optimization import schedule, tgi_optimizers
    from research_a.online.stages import stage_config


@unittest.skipUnless(find_spec("torch"), "Requires torch")
class AlignmentTests(unittest.TestCase):
    def test_statistics_and_padding(self):
        h = torch.randn(7, 5, 96, requires_grad=True)
        mask = torch.arange(5)[None] >= torch.arange(7)[:, None] % 5
        cmd = torch.randn(7, 3)
        x = torch.cat([h.flatten(1), mask.float(), cmd], 1)
        critic = NormalizedCritic(torch.nn.Identity())
        critic.observe(x[:3])
        critic.observe(x[3:])
        v = critic.norm
        valid = h[mask] * v.scale
        torch.testing.assert_close(v.frames.mean, valid.mean(0))
        torch.testing.assert_close(v.frames.var, valid.var(0, correction=0))
        torch.testing.assert_close(v.commands.mean, cmd.mean(0))
        self.assertEqual(v.frames.count, mask.sum())
        self.assertEqual(v.commands.count, 7)
        self.assertTrue((v.scale[6:9] == 0.2).all() and (v.scale[38:67] == 0.05).all())
        out = critic(x)
        self.assertFalse(out[:, :480].reshape(7, 5, 96)[~mask].any())
        torch.testing.assert_close(out[:, 480:485], mask.float())
        out.sum().backward()
        self.assertFalse(h.grad[~mask].any())
        self.assertGreater(h.grad[mask].norm(), 0)
        self.assertEqual(v.frames.count, mask.sum())
        restored = HistoryNorm()
        restored.load_state_dict(v.state_dict())
        torch.testing.assert_close(restored(h, mask, cmd), out)

    def test_initialization_and_legacy(self):
        torch.manual_seed(17)
        old = ColdActor()
        torch.manual_seed(17)
        a = ColdActor(config=stage_config("E2"))
        torch.testing.assert_close(old.net[-1].weight * 0.01, a.net[-1].weight)
        self.assertFalse(a.net[-1].bias.any())
        self.assertEqual((a.action_noise, a.imag_noise), (0.1, 0.2))
        self.assertEqual(a.net[0].in_features, 488)
        self.assertTrue(all(k.startswith("net.") for k in old.state_dict()))

    def test_force_head_compatibility(self):
        model = ForceDynamics((64, 32))
        x = torch.randn(4, 264, requires_grad=True)
        d, c, f = model.forward_full(x)
        torch.testing.assert_close(model(x), torch.cat((d, c), 1))
        self.assertEqual(f.shape, (4, 2, 3))
        f.sum().backward()
        self.assertGreater(x.grad.norm(), 0)
        self.assertIsNone(model.net[-1].weight.grad)

    @unittest.skipUnless(
        find_spec("torch") and hasattr(torch.optim, "Muon"), "Requires Muon"
    )
    def test_optimizer_groups(self):
        from types import SimpleNamespace

        a = ColdActor(config=stage_config("E2"))
        pi = tgi_optimizers(a, "actor")
        world = tgi_optimizers(ForceDynamics((128, 128)), "world")
        value = tgi_optimizers(torch.nn.Linear(5, 1), "critic")
        policy = SimpleNamespace(actor_opts=pi, critic_opts=value)
        self.assertIn(id(a.net[-1].weight), map(id, pi[1].param_groups[0]["params"]))
        self.assertEqual(pi[1].param_groups[0]["betas"], (0.9, 0.95))
        self.assertIsInstance(value[0], torch.optim.Adam)
        for it, ratio in ((0, 4), (850, 2.5), (1700, 1), (100000, 1)):
            stats = schedule(it, world, policy)
            self.assertAlmostEqual(pi[0].param_groups[0]["lr"], stats["lr"] * ratio)
            self.assertAlmostEqual(value[0].param_groups[0]["lr"], stats["lr"])
        self.assertAlmostEqual(stats["lr"], 2e-5)


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class SimulationTests(unittest.TestCase):
    def test_contact_force_changes_predicted_motion(self):
        from research_a.models.rollout import unpack
        from research_a.online.dynamics import (
            ContactDynamics,
            FlatGeometry,
            dynamics_step,
        )
        from research_a.online.env import flat_model

        mj = flat_model()
        geo = FlatGeometry(mj, "cpu")
        model = ContactDynamics((32, 32))
        state = torch.zeros(2, 71)
        state[:, :36] = torch.tensor(mj.key("init_state").qpos.copy())
        state[1, 2] += 0.6
        q = state[:, 7:36].clone()
        state = unpack(state)
        with torch.no_grad():
            # Couple normalized base-Z contact force to body-Z velocity.
            model.net[-1].bias[84 + 8 * 18 + 2] = 1
        following, _, force = dynamics_step(model, geo, state, q, q)
        torch.testing.assert_close(following[0], state[0])
        torch.testing.assert_close(following[3][:, 2], force[:, :, 2].sum(1) / 350)
        self.assertGreater(following[3][0, 2].item(), 0.01)
        self.assertLess(force[1].abs().max().item(), 1e-10)
        following[3][0, 2].backward()
        self.assertGreater(model.net[-1].bias.grad[71].abs().item(), 0)

    def test_forces_pose_and_replay(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        import mujoco
        import numpy as np

        from research_a.models.rollout import unpack
        from research_a.online.collector import Collector
        from research_a.online.dynamics import FlatGeometry, objective
        from research_a.online.env import FlatG1
        from research_a.online.tgi_flat import FlatReward

        cfg = stage_config("E4")
        e = FlatG1(4, config=cfg, foot_sensors=True)
        d = mujoco.MjData(e.model)
        d.qpos[:] = e.initial.cpu().numpy()
        self.assertAlmostEqual(d.qpos[2], 0.78, places=6)
        np.testing.assert_allclose(d.qpos[[7, 10, 11]], [-0.18, 0.40, -0.22])
        for _ in range(4):
            e.step(torch.zeros_like(e.ctrl))
            d.ctrl[:] = e.ctrl[0].cpu().numpy()
            trace = []
            for _ in range(10):
                mujoco.mj_step(e.model, d)
                trace.append(
                    [
                        -d.sensor(s + "_ground_force").data.copy()
                        for s in ("left", "right")
                    ]
                )
            np.testing.assert_allclose(
                e.foot_forces[0].cpu().numpy(), trace, atol=0.1, rtol=1e-3
            )
        self.assertGreater(e.foot_forces[0, :, :, 2].mean(), 0)
        e.reset()
        a = ColdActor(config=cfg).cuda()
        c = Collector(e, a)
        geo = FlatGeometry(e.model, e.device)
        c.flat_reward = FlatReward(geo, e.joints, impact=True)
        c.collect(10)
        self.assertEqual(a.norm.frames.count, 40)
        b = c.replay.sample(4)
        torch.testing.assert_close(
            c.replay.data["foot_force"][9], e.foot_forces.mean(1)
        )
        model = ForceDynamics((64, 32)).cuda()
        diagnostics = {}
        loss, *_ = objective(model, geo, b, diagnostics=diagnostics)
        loss.backward()
        self.assertGreater(model.force_head.weight.grad.norm(), 0)
        s = unpack(e.state())
        args = (
            s,
            c.command,
            c.active.float(),
            e.joints.default[None],
            e.joints.default[None],
        )
        f = e.qpos.new_zeros(4, 2, 3)
        baseline = c.flat_reward(*args, f)
        f[:, 0, 0] = 330
        f[:, 0, 2] = 440
        torch.testing.assert_close(c.flat_reward(*args, f), baseline - 0.02)
