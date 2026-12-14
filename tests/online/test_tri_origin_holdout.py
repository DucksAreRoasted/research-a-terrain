import numpy as np
import pytest
import torch

from scripts.online.tri_neighborhood import ANCHORS
from scripts.online.tri_origin_holdout import BATCHES, pad
from scripts.online.tri_origin_validate import comparisons


def test_templates_are_distinct():
    new = [a for g in BATCHES.values() for a in g]
    assert len(set(new)) == 12
    assert not set(new).intersection(a for g in ANCHORS.values() for a in g)


def test_padding_never_crosses_template():
    keep = torch.ones(18, dtype=torch.bool)
    keep[[0, 3, 6, 13]] = False
    ids = torch.arange(len(keep))
    src = {"keep": keep, "prev": ids, "photos": ids[None, :]}
    out = pad(src)
    assert out["keep"].all()
    assert out["prev"].tolist() == out["photos"][0].tolist()
    assert torch.equal(out["prev"] % 6, ids % 6)
    assert torch.equal(out["prev"][keep], ids[keep])
    assert keep.sum() == 14
    keep[12] = False
    with pytest.raises(ValueError):
        pad(src)


def test_fixed_controls_use_changed_physics():
    q0 = np.tile([0.0, 1.0, 0.0, 0.0, 0.0, 99.0], (4, 1, 1))
    p0 = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    q = q0.copy()
    q[1, 0, 2] = 8
    p = np.array([[0.0, -2.0, 3.0, 0.0, 0.0, 0.0]])
    x = comparisons(q0, p0, q, p)
    assert x.raw.item() == x.frozen.item() == -2
    assert x.updated.item() == 3
    assert x.random.item() == -0.75
    assert x.real_delta.item() == 5
