from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Install training dependencies")
class OneStepTests(TestCase):
    def test_scales_and_restore(self):
        import torch

        from research_a.models.one_step import DynamicsMLP

        model = DynamicsMLP()
        x = torch.ones(4, 264)
        y = torch.ones(4, 72)
        model.fit_scales(x, y)
        self.assertTrue((model.x_scale > 0).all())
        self.assertTrue((model.x_scale[196:] == 1).all())
        self.assertTrue((model.x_mean[196:] == 0).all())
        copy = DynamicsMLP()
        copy.load_state_dict(model.state_dict())
        out = copy(x)
        self.assertEqual(out.shape, (4, 72))
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, model(x))

    def test_switch_score(self):
        import numpy as np

        from experiments.world_model.validate_one_step import scores

        now = np.array([[0, 1], [1, 0]], bool)
        actual = ~now
        r = scores(np.zeros((2, 6)), now, actual, now)
        self.assertEqual(r["switches"]["fn"], 4)
        self.assertEqual(r["touchdown"]["fn"], 2)
        self.assertEqual(r["liftoff"]["f1"], 0)
