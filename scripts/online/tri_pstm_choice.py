"""Choose one of three fixed world-model scenarios from a measured front position."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["anchor", "trial"]
LIB = ["center", "near", "far"]


def decide(scores, observations, library):
    # No simulator rewards or execution-geometry labels used for selection.
    bank = scores[scores.edit.isin(LIB) & (scores.pulse < 5)].pivot(
        index=KEY + ["edit"], columns="pulse", values="wm"
    )
    margin = bank.sub(bank[0], axis=0)
    loc = library.loc[observations.anchor, LIB].to_numpy()
    outputs = []
    for rule in ["center", "refine0", "refine1", "refine2", "mean", "lcb"]:
        ids = observations[KEY].copy()
        if rule in ("mean", "lcb"):
            grouped = margin.groupby(level=KEY)
            rank = grouped.mean()
            if rule == "lcb":
                rank = rank - 0.5 * grouped.std(ddof=0)
            ranks = rank.loc[pd.MultiIndex.from_frame(ids)].to_numpy()
            ids["scenario"] = "all"
        else:
            estimate = observations[rule].to_numpy() if rule != "center" else loc[:, 0]
            idx = abs(loc - estimate[:, None]).argmin(1)
            ids["scenario"] = np.array(LIB)[idx]
            ranks = margin.loc[pd.MultiIndex.from_frame(ids)].to_numpy()
        if not np.isfinite(ranks).all():
            raise ValueError("Bad scores")
        ids["pulse"] = ranks.argmax(1)
        ids["rule"] = rule
        ids["forecast"] = ranks.max(1)
        outputs.append(ids)
    return pd.concat(outputs, ignore_index=True)


def evaluate(root, p3):
    import json

    meta = json.loads((p3 / "protocol.json").read_text())
    library = pd.DataFrame({k: [row[0] for row in meta["geometries"][k]] for k in LIB})
    data = pd.read_csv(root / "cases.csv")
    scores = pd.read_csv(p3 / "scores.csv")
    repeats = pd.read_csv(p3 / "repeats.csv") if (p3 / "repeats.csv").exists() else None
    results = []
    for edit in ["center", "hidden_a", "hidden_b"]:
        obs = data[data.edit == edit].copy()
        if len(obs) != len(scores[(scores.edit == edit) & (scores.pulse == 0)]):
            raise ValueError("Incomplete starts")
        pick = decide(
            scores[KEY + ["edit", "pulse", "wm"]],
            obs[KEY + ["refine0", "refine1", "refine2"]],
            library,
        )
        # Retrospective controls, isolated from observation-based selection.
        nearest = {"center": "center", "hidden_a": "near", "hidden_b": "far"}[edit]
        controls = []
        for rule, scenario in [("oracle_x", nearest), ("oracle_full", edit)]:
            bank = scores[(scores.edit == scenario) & (scores.pulse < 5)].pivot(
                index=KEY, columns="pulse", values="wm"
            )
            c = bank.idxmax(axis=1).rename("pulse").reset_index()
            c["forecast"] = (bank.max(axis=1) - bank[0]).to_numpy()
            controls.append(c.assign(scenario=scenario, rule=rule))
        pick = pd.concat([pick, *controls], ignore_index=True)
        pick["nearest"] = pick.scenario == nearest
        pick["edit"] = edit
        if repeats is None:
            actual = scores[scores.edit == edit].copy()
            base = actual[actual.pulse == 0].set_index(KEY).physics.rename("base")
            actual = actual.join(base, on=KEY)
            actual["gain"] = actual.physics - actual.base
            actual["repeat"] = 0
        else:
            actual = repeats[repeats.edit == edit]
        result = pick.merge(
            actual[KEY + ["pulse", "gain", "repeat", "passed"]], on=KEY + ["pulse"]
        )
        if len(result) != len(pick) * actual.repeat.nunique():
            raise ValueError("Missing outcomes")
        results.append(result)
    cases = pd.concat(results)
    cases["harm"] = cases.gain < -0.005
    cases["acted"] = cases.pulse > 0
    cases.to_csv(root / "choices.csv", index=False, float_format="%.9f")
    summary = cases.groupby(["edit", "repeat", "rule"]).agg(
        n=("gain", "size"),
        nearest=("nearest", "sum"),
        gain=("gain", "mean"),
        acted=("acted", "sum"),
        harm=("harm", "sum"),
        passed=("passed", "sum"),
    )
    summary.to_csv(root / "decisions.csv", float_format="%.9f")
    print(summary.groupby(level=["edit", "rule"]).mean().round(5))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("p3", type=Path)
    args = p.parse_args()
    for split in ["dev", "test"]:
        evaluate(args.root / split, args.p3 / split)
