"""Frozen TRI calibration. Split by complete layouts, select before looking at labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_candidates import KEY, TERMS

BASIC = [
    "gain",
    "baseline",
    "gain8",
    "gain16",
    "gain24",
    "action_spread",
    "contact_spread",
    "foot_spread",
    "uncertain",
    "termination",
]
FEATURES = BASIC + list(TERMS) + ["base_" + k for k in TERMS]
RULES = ["raw", "scalar", "spread", "geometry", "speed", "full", "conservative"]
RIDGE = 100.0
BETA = 0.5


def design(d, fields):
    x = d[fields].to_numpy(float)
    return np.column_stack((x, abs(x)))


def ridge(x, y):
    mean = x.mean(0)
    std = x.std(0)
    std[std < 1e-7] = 1
    a = (x - mean) / std
    w = np.linalg.solve(a.T @ a + RIDGE * np.eye(a.shape[1]), a.T @ (y - y.mean()))
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weight": w.tolist(),
        "bias": float(y.mean()),
    }


def apply(params, x):
    return (x - params["mean"]) / params["std"] @ params["weight"] + params["bias"]


def fit(train):
    error = (train.gain - train.real).to_numpy()
    x = design(train, FEATURES)
    denom = train.gain @ train.gain
    model = {
        "scalar": float(max(0, train.gain @ train.real / denom)) if denom else 0.0,
        "spread": ridge(design(train, BASIC), error),
        "full": ridge(x, error),
        "risk": ridge(x, abs(error)),
        "features": FEATURES,
        "beta": BETA,
    }
    for term in TERMS:
        model[term] = ridge(x, (train[term] - train["sim_" + term]).to_numpy())
    return model


def predict(model, d):
    if list(d.columns) != FEATURES or model["features"] != FEATURES:
        raise ValueError("Only WM features permitted")
    x = design(d, FEATURES)
    g = d.gain.to_numpy()
    geom = g - apply(model["hiking_edge"], x) - apply(model["support"], x)
    full = g - apply(model["full"], x)
    risk = np.maximum(0, apply(model["risk"], x))
    return {
        "raw": g,
        "scalar": g * model["scalar"],
        "spread": g - apply(model["spread"], design(d, BASIC)),
        "geometry": geom,
        "speed": geom - apply(model["speed"], x),
        "full": full,
        "conservative": full - model["beta"] * risk,
    }


def decisions(test, scores, coverage):
    # Each group has four pulsed actions. Zero is always available for the natural operating point.
    index = test.iloc[::4][KEY].reset_index(drop=True)
    if (
        test.duplicated(KEY + ["pulse"]).any()
        or not np.array_equal(test.pulse, np.tile(np.arange(1, 5), len(index)))
        or not test[KEY]
        .reset_index(drop=True)
        .equals(index.loc[index.index.repeat(4)].reset_index(drop=True))
    ):
        raise ValueError("Invalid candidate groups")
    out = []
    for rule, s in scores.items():
        values = s.reshape(-1, 4)
        j = values.argmax(1)
        pos = np.arange(len(j)) * 4 + j
        top = s[pos]
        if coverage is None:
            choose = top > 0
        else:
            choose = np.zeros(len(top), dtype=bool)
            choose[np.argsort(-top, kind="stable")[: round(coverage * len(top))]] = True
        # Read simulation labels after pulse selection and budgeting.
        out.append(
            index.assign(
                rule=rule,
                coverage="natural" if coverage is None else str(coverage),
                choice=np.where(choose, j + 1, 0),
                score=top,
                selected=choose,
                predicted=np.where(
                    choose, scores["full" if rule == "conservative" else rule][pos], 0.0
                ),
                actual=np.where(choose, test.real.to_numpy()[pos], 0.0),
            )
        )
    return pd.concat(out, ignore_index=True)


def evaluate(model, test):
    test = test.sort_values(KEY + ["pulse"]).reset_index(drop=True)
    scores = predict(model, test[FEATURES])
    return pd.concat(
        [decisions(test, scores, k) for k in (None, 0.25, 0.5, 0.75)], ignore_index=True
    )


def summary(d):
    rows = []
    for (budget, rule), x in d.groupby(["coverage", "rule"]):
        y = x.loc[x.selected, "actual"]
        rows.append(
            {
                "coverage": budget,
                "rule": rule,
                "n": len(x),
                "chosen": len(y),
                "benefit": int((y > 0.005).sum()),
                "harm": int((y < -0.005).sum()),
                "mean": x.actual.mean(),
                "bias": (x.predicted - x.actual).mean(),
                "mae": (x.predicted - x.actual).abs().mean(),
                "tail10": y.nsmallest(max(1, int(np.ceil(0.1 * len(y))))).mean(),
            }
        )
    return pd.DataFrame(rows)


def swaps(model, test):
    """Cross the intervention mask and chosen pulse at 50% coverage on the same forks."""
    test = test.sort_values(KEY + ["pulse"]).reset_index(drop=True)
    scores = predict(model, test[FEATURES])
    choices = decisions(test, scores, 0.5)
    actual = test.real.to_numpy().reshape(-1, 4)
    base = scores["raw"].reshape(-1, 4).argmax(1)
    on = choices.loc[choices.rule == "raw", "selected"].to_numpy()
    rows = []
    for rule, s in scores.items():
        pick = s.reshape(-1, 4).argmax(1)
        active = choices.loc[choices.rule == rule, "selected"].to_numpy()

        def outcome(mask, action, actual=actual):
            return actual[np.arange(len(action)), action] * mask

        a, b, c, d = (
            outcome(on, base),
            outcome(active, base),
            outcome(on, pick),
            outcome(active, pick),
        )
        window = ((b - a) + (d - c)) / 2
        pulse = ((c - a) + (d - b)) / 2
        np.testing.assert_allclose(window + pulse, d - a, atol=1e-9)
        rows.append(
            {
                "rule": rule,
                "both": (on & active).sum(),
                "changed_pulse_in_common": (on & active & (pick != base)).sum(),
                "raw": a.mean(),
                "only_timing": b.mean(),
                "only_pulse": c.mean(),
                "both_changes": d.mean(),
                "timing_delta": window.mean(),
                "pulse_delta": pulse.mean(),
                "timing_harm": (b < -0.005).sum(),
                "pulse_harm": (c < -0.005).sum(),
            }
        )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    train, test = [pd.read_csv(f) for f in (args.train, args.test)]
    if set(train.row) & set(test.row):
        raise ValueError("Layouts overlap")
    args.out.mkdir(exist_ok=False, parents=True)
    model = fit(train)
    (args.out / "model.json").write_text(json.dumps(model, indent=2))
    swaps(model, test).to_csv(args.out / "swaps.csv", index=False, float_format="%.9f")
    cv = pd.concat(
        [
            evaluate(fit(train[train.row != r]), train[train.row == r])
            for r in sorted(train.row.unique())
        ]
    )
    for name, data in [("cv", cv), ("holdout", evaluate(model, test))]:
        data.to_csv(args.out / f"{name}_choices.csv", index=False, float_format="%.9f")
        metrics = summary(data)
        metrics.to_csv(args.out / f"{name}.csv", index=False, float_format="%.9f")
        print(
            name,
            metrics[metrics.coverage.isin(["0.5", "natural"])]
            .round(5)
            .to_string(index=False),
        )


if __name__ == "__main__":
    main()
