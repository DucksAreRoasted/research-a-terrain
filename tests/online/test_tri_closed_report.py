import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_closed_report import ORIGINS, choices, decide


def fixture():
    q = np.zeros((2, 6, 4))
    q[:, 5] = 100
    q[0, 1] = 2
    q[1, 2] = 1
    q[1, 3, 1:] = 3
    d = pd.DataFrame(q.reshape(-1, 4), columns=ORIGINS)
    return d.assign(
        split="B",
        tile=2,
        trial=1,
        cm=np.repeat([0, 2], 6),
        pulse=np.tile(np.arange(6), 2),
        physics=np.arange(12),
    )


def test_closed_selection_and_carry():
    d = fixture()
    c = choices(d.sample(frac=1, random_state=342))
    assert c["raw"].pulse.tolist() == [1, 2]
    assert c["x4"].pulse.tolist() == [1, 3]
    assert c["frozen"].physics.tolist() == [1, 7]
    assert c["none"].physics.tolist() == [0, 6]
    assert c["sham"].physics.tolist() == [5, 11]
    assert c["single0"].equals(c["raw"])
    with pytest.raises(ValueError):
        choices(d.iloc[1:])


def test_no_physical_labels_in_decision():
    x = fixture()
    with pytest.raises(ValueError):
        decide(x)
    a = choices(x)
    b = choices(x.assign(physics=-x.physics))
    for name in a:
        np.testing.assert_array_equal(a[name].pulse, b[name].pulse)


def test_crossed_timing_uses_best_nonzero_even_if_negative():
    a = np.full((2, 6, 4), -10.0)
    a[:, 0] = 0
    a[0, 1, 0] = -1
    a[0, 2, 1:] = 6
    a[1, 3, 0] = 1
    a[1, 4, 1:] = -1
    d = decide(pd.DataFrame(a.reshape(-1, 4), columns=ORIGINS))
    assert d["raw"].tolist() == [0, 3]
    assert d["x4"].tolist() == [2, 0]
    assert d["raw_on_x4"].tolist() == [1, 0]
    assert d["x4_on_raw"].tolist() == [0, 4]


def test_score_error_for_fixed_winners():
    from scripts.online.tri_closed_report import summarize

    d = fixture().assign(
        gain32=0.5,
        gain192=0,
        passed96=False,
        passed192=False,
        survived=True,
        hit=True,
        post_mm=0,
        post10=0,
        post40=0,
        impact_mm=0,
        overhang=0,
        load_ms=0,
        slip_mm=0,
        side=0,
    )
    row = next(summarize(d, "first"))
    assert row["raw_by_raw_bias"] == 0.5
    assert row["x4_by_raw_bias"] == -0.5
    assert row["x4_by_raw_mae"] == 0.5
    assert row["x4_by_x4_bias"] == 1.75
