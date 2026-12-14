import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_slip_room import SCORES, evaluate, prepare, report


def sample():
    d = pd.DataFrame(
        {"trial": np.repeat(np.arange(5), 6), "pulse": np.tile(np.arange(6), 5)}
    )
    d = d.assign(
        split="A",
        tile=2,
        cm=-1,
        load_ms=94,
        passed192=True,
        side=1,
        hit=True,
        first_ms=np.repeat([540, 542, 638, 640, np.nan], 6),
        overhang=0.1,
        gain32=1.0,
        gain192=2.0,
        post_mm=np.tile([8, 6.5, 5, 4, 3, 0], 5),
    )
    d.loc[d.pulse == 2, "gain32"] = 0.0
    d.loc[d.pulse == 3, "side"] = 0
    d.loc[d.pulse == 4, "load_ms"] = 80
    d.loc[d.trial == 4, "post_mm"] = np.nan
    for k in SCORES:
        d[k] = np.tile([5, 4, 3, 2, 1, 99], 5)
    return d.assign(post10=d.post_mm, post40=d.post_mm)


def test_blind_replay_and_coverage():
    a = prepare(sample())
    b = a.copy()
    b.loc[b.pulse == 1, "post_mm"] = 10.0
    r = {d.rule.iloc[0]: d for d in evaluate(a, b)}
    assert r["strict"].coverage.tolist() == [
        "full",
        "partial",
        "partial",
        "late",
        "miss",
    ]
    assert r["strict"].chosen.tolist() == [1, 1, 1, 1, 0]
    assert r["strict"].post_mm.iloc[0] == 2.0
    assert r["strict"].confirmed.sum() == 0
    assert r["free"].chosen.tolist() == [2, 2, 2, 2, 0]
    assert r["strict2"].changed.sum() == 0
    assert r["strict"].post_mm.isna().sum() == 1


def test_missing_and_mismatched_candidates_rejected():
    a = sample()
    with pytest.raises(ValueError):
        prepare(a.iloc[:-1])
    with pytest.raises(AssertionError):
        list(evaluate(a, a.assign(wm=0.0)))
    b = a.copy()
    b.loc[b.pulse == 1, "passed192"] = False
    rows = pd.DataFrame(
        report(pd.concat([a.assign(run="first"), b.assign(run="repeat")]))
    )
    g = rows.query("group=='all' and rule=='strict'")
    assert g.changed.tolist() == [4, 0]
    assert g.lost.tolist() == [4, 0]
