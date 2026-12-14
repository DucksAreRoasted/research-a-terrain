import numpy as np
import pytest
import torch

from scripts.online.tri_neighborhood import EDITS, parameters, scene


def test_geometry_changes_are_consistent_and_stairs_not_narrowed():
    np.testing.assert_array_equal(
        parameters("dev", "center")[:2], parameters("dev", "narrow")[:2]
    )
    assert set(parameters("dev", "center")).isdisjoint(parameters("test", "center"))
    for name in EDITS:
        atlas = scene("test", name)
        p = parameters("test", name)
        pts = torch.tensor([[x + 0.12, 4 + y] for x, h, y, w in p]) + torch.tensor(
            atlas.origins[:, :2]
        )
        heights = atlas.lookup("cpu").query(pts)[0]
        torch.testing.assert_close(heights, torch.tensor([h for _, h, _, _ in p]))
        for i, (x, h, y, w) in enumerate(p):
            top = atlas.tiles[i][0][1].top
            assert top[:, 0].min() == pytest.approx(x)
            assert np.ptp(top[:, 1]) == pytest.approx(w or 8.0)


def test_decisions_ignore_future_and_hidden_labels():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_consistency import HIDDEN, choose

    d = pd.MultiIndex.from_product(
        [range(6), range(6), list(EDITS), range(6)],
        names=["anchor", "trial", "edit", "pulse"],
    ).to_frame(index=False)
    d["physics"] = d["wm"] = np.random.default_rng(222).normal(size=len(d))
    base = choose(d)
    d["physics"] = -999.0
    d.loc[d.edit.isin(HIDDEN) | (d.pulse == 5), "wm"] = 1e5
    d.loc[(d.anchor < 2) & d.edit.isin(["left", "right", "narrow"]), "wm"] = -1e5
    pd.testing.assert_frame_equal(base, choose(d))
    half = base[base.budget == "half"]
    assert ((half.pulse > 0).groupby([half.anchor, half.rule]).sum() == 3).all()


def test_rank_rejects_fragile_action_and_is_relative_to_baseline():
    pytest.importorskip("pandas")
    from scripts.online.tri_consistency import rank

    x = np.array([[[0.0, 1.0, 0.2, -1.0, -1.0]], [[0.0, -1.0, 0.2, -1.0, -1.0]]])
    scores, agreement, positive = rank(x)
    assert scores["raw"].argmax() == 1
    assert scores["lcb"].argmax() == 2
    assert scores["positive"].argmax() == 2
    assert agreement[0, 1] == 0.5
    assert positive[0, 2] == 1
    shifted = rank(x + np.array([4.0, -2.0])[:, None, None])[0]
    for k in scores:
        np.testing.assert_allclose(scores[k], shifted[k], atol=1e-12)


def test_crossed_preserves_timing_and_uses_other_best_even_when_inactive():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_p3_audit import crossed

    data = pd.DataFrame(
        {
            "anchor": [0] * 4,
            "trial": [0, 1] * 2,
            "rule": ["raw"] * 2 + ["lcb"] * 2,
            "pulse": [1, 0, 0, 4],
            "best_nonzero": [1, 2, 3, 4],
        }
    )
    result = crossed(data).pivot(index="trial", columns="rule", values="pulse")
    assert result.raw_timing_lcb_action.tolist() == [3, 0]
    assert result.lcb_timing_raw_action.tolist() == [0, 2]
    assert result.noop.tolist() == [0, 0]
