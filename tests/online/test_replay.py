"""CPU replay oracles and an optional physical collector integration test."""

import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from research_a.online.collector import ColdActor, Collector, proprioception
    from research_a.online.replay import OnlineReplay


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.pool = OnlineReplay(2, "cpu", capacity=16)

    def write(self, t, periods=(13, 1000)):
        period = torch.tensor(periods)
        step = t % period
        end = step + 1 == period
        state = (torch.arange(2) * 10000 + t).float()[:, None].expand(-1, 71)
        self.pool.append(
            state=state,
            next_state=state + 1,
            episode=t // period,
            step=step,
            fallen=end & torch.tensor([True, False]),
            timeout=end & torch.tensor([False, True]),
            frame=state[:, :1].expand(-1, 96).requires_grad_(),
            target=state[:, :29].requires_grad_(),
            previous=state[:, :29] - 1,
        )

    def read(self, t, e=0):
        return self.pool.read(torch.tensor([t]), torch.tensor([e]))

    def test_wrap_and_history_oracle(self):
        for t in range(53):
            self.write(t)
            if t < 7:
                self.assertIsNone(self.pool.sample(4))
                continue
            b = self.pool.sample(24)
            self.assertFalse(any(v.requires_grad for v in b.values()))
            torch.testing.assert_close(
                b["state"][:, :, 0],
                (b["env"] * 10000 + b["start"])[:, None].float() + torch.arange(9),
            )
            self.assertTrue((b["episode"] == b["episode"][:, :1]).all())
        # Retained ticks 37..52. Tick 39 is a real reset only in world 0.
        self.assertRaises(ValueError, self.read, 39, 1)
        self.assertRaises(ValueError, self.read, 37)
        self.assertRaises(ValueError, self.read, 23)
        self.assertRaises(ValueError, self.read, 46)
        b = self.read(39)
        self.assertEqual(b["history_mask"].tolist(), [[False] * 4 + [True]])
        self.assertEqual(b["history"][0, :, 0].tolist(), [0, 0, 0, 0, 39])
        b = self.read(44)
        self.assertTrue(b["fallen"][0, -1])
        self.assertEqual(b["state"][0, -1, 0], 52)
        self.assertEqual(b["history"][0, :, 0].tolist(), list(range(40, 45)))
        self.pool.generation[44 % 16] -= 16
        self.assertRaises(RuntimeError, self.read, 44)

    def test_too_short_and_timeout(self):
        for t in range(24):
            self.write(t, (5, 7))
        self.assertIsNone(self.pool.sample(8))
        self.setUp()
        for t in range(9):
            self.write(t, (5, 8))
        b = self.pool.sample(12)
        self.assertTrue(b["timeout"][:, -1].all())
        self.assertFalse(b["fallen"].any())
        self.assertRaises(ValueError, self.write, 10, (5, 8))
        self.assertEqual(self.pool.count, 9)

    def test_imagination_does_not_require_survival(self):
        for t in range(5):
            self.write(t, (5, 5))
        self.assertIsNone(self.pool.sample(4))
        b = self.pool.read(torch.tensor([4]), torch.tensor([0]), starts_only=True)
        self.assertEqual(b["state"].shape, (1, 1, 71))
        self.assertEqual(b["history"][0, :, 0].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(
            set(b), {"env", "start", "state", "previous", "history", "history_mask"}
        )
        self.assertIsNotNone(self.pool.sample(8, starts_only=True))

    def test_no_future_in_history(self):
        for t in range(12):
            self.write(t)
        a = self.read(3)
        self.pool.data["frame"][4:] = -1
        torch.testing.assert_close(self.read(3)["history"], a["history"])
        self.assertRaises(ValueError, self.read, 3, -1)

    def test_proprioception(self):
        x = torch.zeros(2, 71)
        x[0, 3] = 1
        x[1, 6] = 1
        x[1, :3] = 42
        x[:, 36] = torch.tensor([1.0, -1.0])
        h = proprioception(x, torch.zeros(29), torch.ones(2, 29))
        self.assertEqual(h.shape, (2, 96))
        torch.testing.assert_close(h[0], h[1])
        self.assertEqual(h[0, :6].tolist(), [0, 0, -1, 1, 0, 0])


@unittest.skipUnless(find_spec("mjlab") and find_spec("torch"), "Requires mjlab")
class CollectorTest(unittest.TestCase):
    def test_load_trace_against_cpu(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        import mujoco
        import numpy as np

        from research_a.online.env import FlatG1

        e = FlatG1(1, foot_sensors=True)
        m = e.model
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("init_state").id)
        cmd = torch.zeros_like(e.ctrl)
        cmd[0, 0] = 0.1
        for _ in range(4):
            e.step(cmd)
            d.ctrl[:] = e.ctrl[0].cpu().numpy()
            trace = []
            for _ in range(10):
                mujoco.mj_step(m, d)
                trace.append(
                    [
                        abs(d.sensor(f"{side}_ground_force").data[2])
                        for side in ("left", "right")
                    ]
                )
            np.testing.assert_allclose(
                e.loads[0].cpu().numpy(), trace, atol=0.1, rtol=1e-3
            )

    def test_physics_boundary(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        from research_a.online.env import FlatG1

        e = FlatG1(4, max_steps=10, foot_sensors=True)
        c = Collector(e, ColdActor().cuda())
        c.collect(3)
        live = c.history.clone()
        c.collect(4)
        e.qpos[0, 2] = 0.4
        # Keep the transition boundary consistent with the injected perturbation.
        c.replay.data["next_state"][6, 0, 2] = 0.4
        c.collect(1)
        b = c.replay.read(
            torch.zeros(4, device=e.device, dtype=torch.long),
            torch.arange(4, device=e.device),
        )
        self.assertTrue(b["fallen"][0, -1])
        self.assertLess(b["state"][0, -1, 2], 0.5)
        self.assertGreater(e.qpos[0, 2], 0.5)
        self.assertTrue((b["load"][1:].amax(dim=(0, 1, 2)) > 35).all())
        self.assertFalse(c.history[0].any())
        c.collect(8)
        restored = c.replay.read(
            torch.tensor([2], device=e.device), torch.tensor([1], device=e.device)
        )
        torch.testing.assert_close(restored["history"][0], live[1], rtol=0, atol=0)
        torch.testing.assert_close(restored["impulse"], restored["load"].sum(2) * 0.002)
        b = c.replay.read(
            torch.tensor([8], device=e.device), torch.tensor([0], device=e.device)
        )
        self.assertTrue(torch.equal(c.replay.data["frame"][8, 0], b["history"][0, -1]))
        self.assertEqual(b["history_mask"].sum(), 1)
        self.assertFalse(b["contact"][0, 0].any())
        torch.testing.assert_close(b["previous"][0, 0], e.joints.default)
        torch.testing.assert_close(
            b["target"], e.joints.targets(b["action"] + b["noise"])
        )
        self.assertTrue(all(p.grad is None for p in c.actor.parameters()))
