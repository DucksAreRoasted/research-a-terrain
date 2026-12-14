"""Post-selection diagnostics: numerical sensitivity, anchor influence and informed WM control."""

import argparse
from pathlib import Path

import pandas as pd

from scripts.online.tri_consistency import EPS, HIDDEN


def crossed(on):
    key = ["anchor", "trial"]
    wide = on.pivot(index=key, columns="rule", values=["pulse", "best_nonzero"])
    parts = [on, wide.index.to_frame(index=False).assign(rule="noop", pulse=0)]
    for timing, action in [("raw", "lcb"), ("lcb", "raw")]:
        pulse = wide.best_nonzero[action].where(wide.pulse[timing] > 0, 0)
        parts.append(
            pulse.rename("pulse")
            .reset_index()
            .assign(rule=f"{timing}_timing_{action}_action")
        )
    return pd.concat(parts, ignore_index=True)


def audit(root):
    scores = pd.read_csv(root / "scores.csv")
    select = pd.read_csv(root / "decisions.csv")
    on = crossed(select[select.budget == "half"])
    if (root / "repeats.csv").is_file():
        trials = pd.read_csv(root / "repeats.csv")
    else:
        trials = scores[scores.edit.isin(("center", *HIDDEN))].copy()
        base = trials[trials.pulse == 0].set_index(["anchor", "trial", "edit"]).physics
        trials["gain"] = (
            trials.physics
            - base.loc[
                pd.MultiIndex.from_frame(trials[["anchor", "trial", "edit"]])
            ].to_numpy()
        )
        trials["repeat"] = 0
    parts = []
    for edit, d in trials.groupby("edit"):
        # Counterfactual control with exact terrain at decision time. Never fed back into the original selector.
        informed = []
        for anchor, s in scores[(scores.edit == edit) & (scores.pulse < 5)].groupby(
            "anchor"
        ):
            table = s.pivot(index="trial", columns="pulse", values="wm")
            margin = table.iloc[:, 1:].sub(table[0], axis=0)
            mask = (
                margin.max(axis=1).rank(ascending=False, method="first")
                <= len(margin) // 2
            )
            informed.append(
                pd.DataFrame(
                    {
                        "trial": margin.index,
                        "anchor": anchor,
                        "pulse": margin.idxmax(axis=1).where(mask, 0),
                        "rule": "informed",
                    }
                )
            )
        policy = pd.concat(
            [on[["anchor", "trial", "pulse", "rule"]], *informed], ignore_index=True
        )
        merged = policy.merge(
            d[
                [
                    "repeat",
                    "anchor",
                    "trial",
                    "pulse",
                    "edit",
                    "gain",
                    "passed",
                    "survived",
                ]
            ],
            on=["anchor", "trial", "pulse"],
        )
        if len(merged) != len(policy) * d["repeat"].nunique():
            raise ValueError("Incomplete repeats")
        parts.append(
            merged.assign(
                domain="center" if edit == "center" else "unseen",
                harm=merged.gain < -EPS,
            )
        )
    outcomes = pd.concat(parts)

    def grouped(cols):
        return outcomes.groupby(cols).agg(
            n=("trial", "size"),
            acted=("pulse", lambda s: (s > 0).sum()),
            gain=("gain", "mean"),
            harm=("harm", "sum"),
            passed=("passed", "sum"),
            survived=("survived", "sum"),
        )

    summary = grouped(["domain", "repeat", "rule"])
    summary.to_csv(root / "sensitivity.csv", float_format="%.9f")
    grouped(["edit", "repeat", "rule"]).to_csv(
        root / "by_edit.csv", float_format="%.9f"
    )
    a = outcomes.groupby(["domain", "anchor", "rule"]).gain.mean().unstack()
    a["lcb_minus_raw"] = a.lcb - a.raw
    a["leave_one_out"] = (
        a.groupby(level=0).lcb_minus_raw.transform("sum") - a.lcb_minus_raw
    ) / 5
    a.to_csv(root / "influence.csv", float_format="%.9f")
    print(summary.round(5))
    print(a.round(5).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
