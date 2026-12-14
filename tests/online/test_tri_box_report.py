import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_box_report import COLUMNS, choose, report


def fixture():
    d = pd.DataFrame(np.zeros((12, 4)), columns=COLUMNS)
    d["r32"] = np.tile([0, 2, 0, 0, 0, 100], 2)
    d["r48"] = np.tile([0, 0, 2, 0, 0, 100], 2)
    d = d.assign(
        run=0,
        split="C",
        tile=0,
        trial=np.repeat([0, 1], 6),
        pulse=np.tile(np.arange(6), 2),
        passed=True,
        fixed192=10.0,
        time192=0,
        total800=0,
        peak800=0,
        valid800=1,
        post_mm=0,
        gain32=0,
        gain192=0,
        survived=True,
    )
    d.loc[2, "fixed192"] = 5.0
    d.loc[8, "passed"] = False
    d.loc[8, "fixed192"] = np.nan
    return d


def test_exclude_sham_and_no_physics_in_choice():
    d = fixture()
    with pytest.raises(ValueError):
        choose(d)
    x = choose(d[COLUMNS])
    assert x["r32"].tolist() == [1, 1]
    assert x["r48"].tolist() == [2, 2]
    assert x["sham"].tolist() == [5, 5]


def test_censored_slip_keeps_failures_in_denominator():
    d = fixture()
    row = next(report(d.sample(frac=1, random_state=30)))
    assert row["lost"] == 1 and row["passed"] == 1 and row["n"] == 2
    assert row["fixed192_pairs"] == 1 and row["fixed192_delta"] == -5
    assert row["passed_delta"] == -5
    with pytest.raises(ValueError):
        next(report(d.iloc[:-1]))


def test_repeat_cannot_change_scores():
    d = fixture()
    with pytest.raises(AssertionError):
        list(report(pd.concat([d, d.assign(run=1, r48=0.0)])))


def test_calibration_uses_matching_horizon_and_fixed_action():
    from scripts.online.tri_box_report import calibration

    d = fixture().assign(gain48=0.75, gain64=0.5)
    rows = pd.DataFrame(calibration(d))
    q = rows.query("group=='all' and policy=='r48'").iloc[0]
    assert q.bias == 1.25 and q.measured == 0.75
    q = rows.query("group=='all' and policy=='r32' and scorer=='single'").iloc[0]
    assert q.predicted == 0 and q.act == 2
