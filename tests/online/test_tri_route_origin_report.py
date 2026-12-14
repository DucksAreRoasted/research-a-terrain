import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_route_origin_report import ORIGINS, choose, evaluate, intervals


def test_origins_crossed_and_reject_sham():
    a = np.full((2, 4, 5), -10.0)
    a[:, :, 0] = 0
    a[0, 0, 1] = 1
    a[0, 1:, 2] = -1
    a[1, 0, 3] = -1
    a[1, 1:, 4] = 6
    c = choose(a)
    assert c["raw"].tolist() == [1, 0]
    assert c["x4"].tolist() == [0, 4]
    assert c["x4_on_raw"].tolist() == [2, 0]
    assert c["raw_on_x4"].tolist() == [0, 3]
    with pytest.raises(ValueError):
        choose(np.ones((2, 4, 6)))


def test_physics_never_changes_selection():
    d = pd.DataFrame(
        {
            f"{k}_{i}": [i if k == "wm" else -i]
            for k in ORIGINS + ["physical"]
            for i in range(6)
        }
    )
    d = d.assign(row=1, trial=0, kind="stairs", tick=150)
    a = evaluate(d)
    b = evaluate(d.assign(physical_4=100, physical_5=999))
    assert a.raw_id.item() == b.raw_id.item() == 4
    assert a.x4_id.item() == b.x4_id.item() == 0
    assert a.delta.item() == 4 and b.delta.item() == -100
    assert a.random.item() == -1


def test_constant_layout_differences():
    d = pd.DataFrame(
        {
            "kind": np.repeat(np.arange(6), 5),
            "row": np.tile(np.arange(5), 6),
            "delta": 1.0,
            "mae_delta": -2.0,
        }
    )
    np.testing.assert_allclose(intervals(d), [[1, -2], [1, -2]])
