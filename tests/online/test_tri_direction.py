import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_direction import contrasts, loss_class, losses


def test_contrast_always_uses_same_leg():
    y = np.tile([2.0, 3.0, 9.0, 4.0], (4, 1))
    np.testing.assert_allclose(contrasts(y, np.arange(1, 5)), [-1, 1, 5, -5])
    np.testing.assert_allclose(contrasts(y + 13, np.arange(1, 5)), [-1, 1, 5, -5])
    with pytest.raises(ValueError):
        contrasts(y, np.arange(4))


def test_loss_partition_and_thresholds():
    x = pd.DataFrame(
        {
            "selected": [-0.005, -0.02, -0.02, -0.02, -0.02],
            "reverse": [0, 0.01, -0.01, 0.005, -0.01],
            "other": [0, 0.02, 0.02, -0.005, -0.01],
        }
    )
    assert list(loss_class(x)) == ["not_loss", "reverse", "other", "near", "all_loss"]
    rows = list(losses(x.assign(kind="stairs", split="P1")))
    for r in rows:
        assert sum(r[k] for k in ("reverse", "other", "near", "all_loss")) == r["loss"]
    assert rows[1]["oracle_skip_gain"] == pytest.approx(0.016)
