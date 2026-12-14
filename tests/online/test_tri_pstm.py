import numpy as np
import pytest
import torch

from scripts.online.tri_pstm_replay import refine


def test_bisection_preserves_unknown_and_obeys_interval_bound():
    x = (
        torch.arange(7, dtype=torch.float32)[None, :, None]
        .expand(2, 7, 7)
        .reshape(1, 98)
        / 10
    )
    xy = torch.stack([x, torch.zeros_like(x)], -1)

    def height(q):
        return 0.14 * (q[..., 0] >= 0.213)

    z = height(xy)
    z[:, ::7] = float("nan")
    z[:, 1::7] = 0
    edges = refine(xy, z, height)
    assert edges.shape == (1, 3, 14, 2)
    assert torch.isnan(edges[:, :, :2]).all()
    assert torch.isfinite(edges[:, :, 2:7]).all()
    for j in range(3):
        assert (edges[:, j, 2:7, 0] - 0.213).abs().max() <= 0.05 / (2**j)
    missing = refine(
        xy, z, lambda points: torch.full_like(points[..., 0], float("nan"))
    )
    assert missing[:, 1:].isnan().all()


def test_hidden_scores_cannot_affect_choices():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_pstm_choice import LIB, decide

    scores = pd.MultiIndex.from_product(
        [[0], [0], LIB + ["hidden_a"], range(5)],
        names=["anchor", "trial", "edit", "pulse"],
    ).to_frame(index=False)
    scores["wm"] = np.random.default_rng(5).normal(size=len(scores))
    library = pd.DataFrame([[1.0, 0.98, 1.02]], columns=LIB)
    obs = pd.DataFrame(
        {
            "anchor": [0],
            "trial": [0],
            "refine0": [0.981],
            "refine1": [1.019],
            "refine2": [np.nan],
        }
    )
    before = decide(scores, obs, library)
    scores.loc[scores.edit == "hidden_a", "wm"] = 1e9
    pd.testing.assert_frame_equal(before, decide(scores, obs, library))
    assert before.scenario.tolist()[:4] == ["center", "near", "far", "center"]


def test_geometry_factor_endpoints():
    pytest.importorskip("pandas")
    from scripts.online.tri_neighborhood import EDITS
    from scripts.online.tri_pstm_factor import geometry

    for edit in ["hidden_a", "hidden_b"]:
        assert geometry(edit, 0) == EDITS["center"]
        assert geometry(edit, 7) == EDITS[edit]
        assert geometry(edit, 1) == (EDITS[edit][0], 0, 0, 0)
        assert geometry(edit, 2) == (0, EDITS[edit][1], 0, 0)


def test_factorial_design_and_main_effects():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_pstm_effects import marginal
    from scripts.online.tri_pstm_factor import FACTORS, geometry

    variants = np.array([geometry("hidden_b", mask) for mask in range(16)])
    assert len(np.unique(variants, axis=0)) == 16
    d = pd.DataFrame(
        {
            "anchor": 2,
            "repeat": 0,
            "budget": "half",
            "edit": "hidden_b",
            "factor": FACTORS,
            "gain": variants[:, 2],
            "acted": True,
            "harm": False,
            "passed": 1,
        }
    )
    gap = marginal(d).set_index("component")
    np.testing.assert_allclose(
        gap.loc[list("xhyw"), "gain"], [0, 0, -0.015, 0], atol=1e-9
    )
