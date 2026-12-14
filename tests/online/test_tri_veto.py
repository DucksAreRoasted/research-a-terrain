import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_veto import FEATURES, evaluate, fit, mask, scores, windows


def sample():
    rng = np.random.default_rng(333)
    x = pd.DataFrame(
        {
            k: rng.normal(size=120)
            for k in [*FEATURES, "hiking_edge", "base_hiking_edge", "gain16", "real"]
        }
    )
    x["gain"] = np.tile([1.0, 0.5, -2.0, -1.0], 30)
    x.loc[:3, "real"] = -1.0
    return x.assign(
        row=1,
        kind="stairs",
        trial=np.repeat(np.arange(30), 4),
        tick=150,
        pulse=np.tile([1, 2, 3, 4], 30),
    )


def test_forecast_only_and_pairing():
    d = sample()
    x = windows(d)
    model = fit(x)
    y = windows(d.assign(real=-d.real).sample(frac=1, random_state=3))
    for k, v in scores(model, x[FEATURES]).items():
        np.testing.assert_array_equal(v, scores(model, y[FEATURES])[k])
    with pytest.raises(ValueError):
        scores(model, x)
    with pytest.raises(ValueError):
        windows(d.iloc[1:])
    assert (x.pulse == 1).all()
    assert x.all_loss.iloc[0]


def test_budget_and_accounting():
    x = windows(sample())
    np.testing.assert_array_equal(mask(np.ones(3), 2), [True, True, False])
    for row in evaluate(x, fit(x), "test"):
        if row["rate"] != "frozen":
            assert row["kept"] == round(len(x) * row["rate"])
        assert row["loss_caught"] + row["loss_kept"] == x.loss.sum()
        assert row["gain"] - row["raw_gain"] == pytest.approx(row["delta"])
        assert row["gain"] * len(x) == pytest.approx(
            x.physics.sum() - row["missed_gain"] + row["avoided_loss"]
        )
