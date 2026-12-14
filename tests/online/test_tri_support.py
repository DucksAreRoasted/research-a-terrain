import numpy as np
import pytest

from scripts.online.tri_support import SHIFTS, change


def test_independent_edges():
    assert len(set(SHIFTS.values())) == 9
    for left, right in SHIFTS.values():
        x, h, y, w = change(left, right)
        assert x == h == 0
        assert y + w / 2 == pytest.approx(-left)
        assert y - w / 2 == pytest.approx(right)


def test_first_top_landing_is_per_foot_and_censors_incomplete_trace():
    pytest.importorskip("pandas")
    from scripts.online.tri_support_report import landing

    f = np.zeros((30, 4, 10, 2))
    f[0, 0, :2, 0] = 22
    f[1:6, 0, :, 1] = 30
    f[1:, 2, :, 0] = 40
    f[-1, 3, :, 0] = 25
    slip = np.full_like(f, 3.0)
    slip[:, 0, :, 1] = 0.2
    failed = np.zeros((30, 4), bool)
    failed[4, 2] = True
    m = np.zeros((30, 4, 2))
    d = landing(f, slip, failed, m, m, np.ones_like(failed, float))
    assert d.hit.tolist() == [True, False, True, True]
    assert d.first_ms.iloc[0] == 20
    assert d.side.iloc[0] == 1
    assert d.slip_mm.iloc[0] == pytest.approx(20)
    assert d.post_mm.iloc[0] == pytest.approx(16)
    assert d.slip_mm.iloc[1:].isna().all()
    assert d.tilt_deg.notna().sum() == 1


def test_selection_excludes_combined_edits_and_physical_labels():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_support_report import HIDDEN, choose

    d = pd.MultiIndex.from_product(
        [range(6), range(4), range(6), SHIFTS],
        names=["anchor", "trial", "pulse", "edit"],
    ).to_frame(index=False)
    d["wm"] = np.random.default_rng(3).normal(size=len(d))
    ref = choose(d)
    d.loc[d.edit.isin(HIDDEN) | (d.pulse == 5), "wm"] = 1e6
    d["physics"] = -1e4
    pd.testing.assert_frame_equal(choose(d), ref)
    active = ref[ref.rule.isin(["lcb", "mean", "worst", "base"])]
    assert (active[active.pulse > 0].groupby(["anchor", "rule"]).size() == 2).all()
