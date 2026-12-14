import numpy as np
import pytest
import torch

from research_a.online.wm_terrain import G1Terrain
from scripts.online.tri_origin_collect import shifted, variants
from scripts.online.tri_origin_report import ARMS, ensemble, sensitivity
from scripts.online.tri_resolution_collect import Fine


def test_shift_preserves_world_frame():
    t = torch.arange(100, dtype=torch.float32) * 0.01
    h = t[:, None] + 2 * t[None, :]
    f = Fine(h, 4)
    arms = variants(G1Terrain(h[::4, ::4]), f)
    assert set(arms) == set(ARMS)
    xy = torch.tensor([[0.12, 0.24], [0.647, 0.591]])
    for x in range(4):
        for y in range(4):
            g = shifted(f, x, y)
            torch.testing.assert_close(g.query(xy), xy[:, 0] + 2 * xy[:, 1])
    with pytest.raises(ValueError):
        shifted(f, -1, 2)


def test_disagreement_and_score_averaging():
    data = {k: np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 100.0]]) for k in ARMS}
    data["p20"][0, 2] = 8.0
    assert ensemble(data)["mean4"][0, 2] == 2.0
    q = np.stack([data[k] for k in ["base", "p02", "p20", "p22"]])
    a = sensitivity(q, np.array([[0.0, 0.1, 0.3, 0.0, 0.0, 3.0]]))
    assert a.pair_flip.item() == 0.5
    assert a.base_flip.item() == pytest.approx(1 / 3)
    assert a.range.item() == pytest.approx(0.2)
    assert a.mean_score.item() == 0.3
    assert a.avg_single.item() == pytest.approx(0.15)
