"""Evaluate factorial geometry choices at natural and matched action budgets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def marginal(d):
    # Each contrast averages over all eight settings of the other three components.
    labels = d.factor.replace("base", "").str.replace("s", "yw")
    keys = ["budget", "edit", "anchor", "repeat"]
    metrics = ["gain", "harm", "passed", "acted"]
    parts = []
    for k in "xhyw":
        by = d.groupby([*keys, labels.str.contains(k).rename("corrected")])[
            metrics
        ].mean()
        gap = by.xs(True, level="corrected") - by.xs(False, level="corrected")
        parts.append(gap.assign(component=k).reset_index())
    return pd.concat(parts, ignore_index=True)


def analyze(root, p3):
    scores = pd.read_csv(root / "factor_scores.csv")
    key = ["anchor", "trial", "edit"]
    w = scores.pivot(index=[*key, "factor"], columns="pulse", values="wm")
    if w.isna().any().any():
        raise ValueError("Incomplete predictions")
    if not w.groupby(level=key).size().eq(16).all():
        raise ValueError("Incomplete factorial groups")
    for b in w.index.get_level_values("factor").unique():
        if b in ("base", "x", "h", "xh"):
            continue
        a = b[:-1] or "base"
        stairs = w[w.index.get_level_values("anchor") < 2]
        np.testing.assert_allclose(
            stairs.xs(a, level="factor"),
            stairs.xs(b, level="factor"),
            atol=2e-5,
            rtol=0,
        )
    original = pd.read_csv(p3 / "scores.csv")
    reference = original[original.pulse < 5].pivot(
        index=key, columns="pulse", values="wm"
    )
    for edit in ("hidden_a", "hidden_b"):
        for factor, source in [("base", "center"), ("xhs", edit)]:
            np.testing.assert_allclose(
                w.xs((edit, factor), level=["edit", "factor"]).sort_index(),
                reference.xs(source, level="edit").sort_index(),
                rtol=0,
                atol=2e-5,
            )
    if (p3 / "repeats.csv").exists():
        outcomes = pd.read_csv(p3 / "repeats.csv")
    else:
        outcomes = pd.read_csv(p3 / "scores.csv")
        outcomes = outcomes[outcomes.edit.isin(["hidden_a", "hidden_b"])]
        baseline = outcomes[outcomes.pulse == 0].set_index(key).physics.rename("base")
        outcomes = outcomes.join(baseline, on=key)
        outcomes["gain"] = outcomes.physics - outcomes.base
        outcomes["repeat"] = 0
    margins = w.iloc[:, 1:].sub(w[0], axis=0)
    decisions = margins.idxmax(axis=1).rename("best").reset_index()
    decisions["score"] = margins.max(axis=1).to_numpy()
    group = decisions.groupby(["anchor", "edit", "factor"]).score
    parts = []
    for budget, mask in [
        ("natural", decisions.score > 0),
        (
            "half",
            group.rank(method="first", ascending=False) <= group.transform("size") // 2,
        ),
    ]:
        selected = decisions.assign(pulse=decisions.best.where(mask, 0), budget=budget)
        result = selected.merge(outcomes, on=key + ["pulse"])
        if len(result) != len(selected) * outcomes.repeat.nunique():
            raise ValueError("Missing matched outcomes")
        parts.append(result)
    d = pd.concat(parts)
    d["acted"] = d.pulse > 0
    d["harm"] = d.gain < -0.005
    d["kind"] = np.where(d.anchor < 2, "step", "box")
    marginal(d).to_csv(root / "marginal.csv", index=False, float_format="%.10f")
    stats = d.groupby(["budget", "edit", "kind", "repeat", "factor"]).agg(
        n=("trial", "size"),
        total=("gain", "sum"),
        harm=("harm", "sum"),
        passed=("passed", "sum"),
        acted=("acted", "sum"),
    )
    stats.to_csv(root / "effects.csv", float_format="%.10f")
    agg = (
        stats.groupby(level=["budget", "repeat", "factor"])
        .sum()
        .groupby(level=["budget", "factor"])
        .mean()
    )
    agg["gain"] = agg.total / agg.n
    print(agg.round(5))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("p3", type=Path)
    args = p.parse_args()
    for split in ["dev", "test"]:
        analyze(args.root / split, args.p3 / split)
