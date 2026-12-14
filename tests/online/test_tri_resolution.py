import numpy as np
import torch

from scripts.online.tri_resolution_collect import Fine, Mixed
from scripts.online.tri_resolution_report import anchored


def test_resolution_at_world_coordinates():
    for scale in [1, 2, 4]:
        x = torch.arange(8 * scale + 1, dtype=torch.float32) * (0.04 / scale)
        h = x[:, None] + 2 * x[None, :]
        g = Fine(h, scale)
        q = torch.tensor([[0.085, 0.112], [0.011, 0.09]])
        torch.testing.assert_close(g.query(q), q[:, 0] + 2 * q[:, 1])


def test_mixed_paths():
    a = Fine(torch.zeros(32, 32), 1)
    b = Fine(torch.ones(64, 64), 2)
    g = Mixed(a, b)
    p = torch.full((2, 3), 0.2)
    foot = p[:, None, :].expand(2, 2, 3)
    rot = torch.eye(3).expand(2, 3, 3)
    orient = rot[:, None].expand(2, 2, 3, 3)
    torch.testing.assert_close(
        g.features(p, rot, foot, orient), a.features(p, rot, foot, orient)
    )
    torch.testing.assert_close(g.gap(foot, orient), torch.full((2, 2), -0.8))


def test_center_offsets_cancel():
    base = np.array([[0.0, 2.0, 4.0]])
    center = np.array([[0.0, 3.0, 1.0]])
    change = np.array([[0.0, 5.0, 2.0]])
    np.testing.assert_array_equal(anchored(center, center, base), base)
    np.testing.assert_array_equal(anchored(center, change, base), [[0.0, 4.0, 5.0]])
