import numpy as np
import pandas as pd
import pytest
import torch

from scripts.online.tri_pulse_collect import baseline, direct
from scripts.online.tri_pulse_report import groups, onset, onset_summary


def test_six_lanes():
    a = torch.arange(24).reshape(12, 2)
    assert torch.equal(baseline(a), a[:2].repeat(6, 1))
    with pytest.raises(ValueError):
        baseline(a[:5])


def test_direct_limit_and_magnitude():
    a = torch.zeros(6, 29)
    a[0, 0] = 0.9
    a[1:3, 0] = torch.tensor([0.5, 0.95])
    a[1:3, 1:] = torch.tensor([[0.4], [-0.3]])
    b = direct(a, -torch.ones(1, 29), -1, 1)
    torch.testing.assert_close(b[3:5, 0], a[1:3, 0])
    torch.testing.assert_close(b[3:5, 1:], -a[1:3, 1:])
    torch.testing.assert_close((b[3:5] - b[0]).abs(), (a[1:3] - a[0]).abs())
    torch.testing.assert_close(b[[0, 1, 2, 5]], a[[0, 1, 2, 5]])


def test_onset_and_no_cell():
    a = np.zeros((32, 12, 29))
    a[0, 2:10] = 1
    a[2:, 2] = 3
    c = np.zeros((32, 12), bool)
    c[2, 2] = True
    b = a.copy()
    b[2:, 2] = 1
    ref = pd.DataFrame({"row": [1], "kind": ["stairs"]})
    d = onset({"target": a, "cell": c}, {"target": b}, np.array([True, False]), ref)
    assert d.step.tolist() == [3, 33, 33, 33]
    assert [k for k, _ in groups(d)] == ["all", "stairs"]
    out = list(onset_summary(d.assign(milli=5, seed=121)))
    s = next(v for v in out if v["type"] == "input" and v["group"] == "all")
    assert s["pre_max"] == 0 and s["events"] == 1 and s["post_share"] == 1
    assert s["post_reduction"] == pytest.approx(8 / 9)
    assert s["at_normal"] == 3 and s["at_locked"] == 1


def test_signed_physics_pair():
    from scripts.online.tri_pulse_match import pair, summarize

    t = np.zeros((32, 12, 29))
    t[:, 2] = 2
    t[:, 4] = -2
    t[:, 1::2] = 99
    x = {
        "target": t,
        "reward": t[:, :, 0],
        "cell": t[:, :, 0] != 0,
        "failed": np.zeros((32, 12), bool),
    }
    y = {**x, "target": t.copy()}
    y["target"][1:, 2] = 0
    ref = pd.DataFrame({"row": [1], "kind": ["stairs"], "trial": [0], "tick": [150]})
    d = pair(ref, np.array([True, False]), x, {"normal": x, "fixed_cells": y})
    assert d.normal_err.sum() == 0
    assert d.fixed_cells_err.tolist() == [4, 0, 0, 0, 0]
    assert d.pg.iloc[0] == pytest.approx(-d.pg.iloc[1])
    rows = list(summarize(d.assign(milli=5, seed=121, run=1)))
    a = next(v for v in rows if v["type"] == "input" and v["group"] == "all")
    assert a["routes"] == 1 and a["same_step"] == 2 and a["physical"] == 2
    y["target"][0, 2] = 1
    with pytest.raises(AssertionError):
        pair(ref, np.array([True, False]), x, {"normal": y})
