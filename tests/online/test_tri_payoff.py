import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_payoff import (
    FEATURES,
    evaluate,
    fit,
    positive_mean,
    predict,
    robustness,
    scores,
)


def test_log_link_and_scale():
    a = np.ones((3, 1))
    model = positive_mean(a, np.array([0.0, 0.0, 6.0]), np.zeros((1, 1)))
    assert model["scale"] == 2 and model["coef"] == [0.0]
    with pytest.raises(ValueError):
        positive_mean(a, np.array([-1, 1, 2]), np.zeros((1, 1)))


def test_payoff_forecasts_and_same_budget():
    rng = np.random.default_rng(19)
    d = pd.DataFrame(rng.normal(0, 0.01, (90, len(FEATURES))), columns=FEATURES)
    d["physics"] = d.gain + rng.normal(0, 0.02, len(d))
    d["loss"] = d.physics < -0.005
    d["all_loss"] = d.physics < -0.025
    d["kind"] = np.repeat(["a", "b", "c"], 30)
    d["trial"] = np.arange(len(d)) % 4
    d["row"] = np.arange(len(d)) % 3
    m = fit(d)
    u, v = predict(m, d[FEATURES])
    assert (u > 0).all() and (v > 0).all()
    np.testing.assert_allclose((u - v).mean(), d.physics.mean(), atol=1e-8)
    np.testing.assert_allclose(scores(m, d[FEATURES])["net"], u - v)
    with pytest.raises(ValueError):
        scores(m, d)
    rows = list(evaluate(d, m, "test", scorer=scores))
    for r in robustness(d, "test"):
        assert r["kept"] == round(r["rate"] * len(d) / 100)
        assert r["delta"] == pytest.approx((r["incoming"] - r["outgoing"]) / len(d))
        if r["scope"] == "global":
            original = next(
                a
                for a in rows
                if a["group"] == "all"
                and a["rate"] == r["rate"] / 100
                and a["rule"] == r["rule"]
            )
            assert r["delta"] == pytest.approx(original["delta"])
