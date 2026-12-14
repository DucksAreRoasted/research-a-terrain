"""Offline diagnostic only. Rank by simulated returns and evaluate transfer to held-out edge edits."""

import argparse
from pathlib import Path

import pandas as pd

from scripts.online.tri_support_report import KEY, summarize

HORIZONS = {16: "r16", 32: "physics", 48: "r48", 64: "r64", 96: "long"}


def oracle(d):
    parts = []
    for h, col in HORIZONS.items():
        bank = d[d.pulse.between(1, 4)].pivot(
            index=KEY + ["edit"], columns="pulse", values=col
        )
        rank = (
            bank.max(axis=1)
            .groupby(level=["anchor", "edit"])
            .rank(ascending=False, method="first")
        )
        count = rank.groupby(level=["anchor", "edit"]).transform("size")
        pick = (
            bank.idxmax(axis=1)
            .where(rank <= count // 2, 0)
            .rename("pulse")
            .reset_index()
        )
        for source in ("center", "same"):
            match = (
                pick
                if source == "same"
                else pick[pick.edit == "center"].drop(columns="edit")
            )
            chosen = match.merge(
                d, on=KEY + ["pulse"] + (["edit"] if source == "same" else [])
            )
            if len(chosen) * 6 != len(d):
                raise ValueError("Incomplete outcomes")
            parts.append(chosen.assign(source=source, horizon=h))
    return pd.concat(parts)


def run(root):
    d = pd.read_csv(root / "branches.csv")
    baseline = d[d.pulse == 0].copy()
    for h in HORIZONS:
        baseline[f"hit{h}"] = baseline.first_ms + 6 <= 20 * h
        baseline[f"observed{h}"] = (
            baseline.first_ms + 100 <= 20 * h
        ) & baseline.slip_mm.notna()
    keys = [f"{metric}{h}" for h in HORIZONS for metric in ["hit", "observed"]]
    coverage = baseline.groupby("edit")[keys].sum()
    coverage.to_csv(root / "coverage.csv")
    print(coverage.to_string())
    table = summarize(oracle(d), ["domain", "source", "horizon"])
    table.to_csv(root / "horizon.csv", float_format="%.9f")
    print(table.loc["combined"].round(4).to_string())
    pairs = pd.read_csv(root / "choices.csv").merge(d, on=KEY + ["pulse"])
    rows = []
    for domain, group in pairs.groupby("domain"):
        for lhs, rhs in [
            ("noop", "sham"),
            ("base", "noop"),
            ("mean", "base"),
            ("lcb", "base"),
            ("worst", "base"),
            ("lcb", "noop"),
        ]:
            comparison = group[group.rule == lhs].merge(
                group[group.rule == rhs],
                on=KEY + ["edit"],
                suffixes=("_a", "_b"),
                validate="1:1",
            )

            def delta(col, frame=comparison):
                return frame[col + "_a"] - frame[col + "_b"]

            same = comparison[
                (comparison.side_a == comparison.side_b)
                & (comparison.load_ms_a >= 80)
                & (comparison.load_ms_b >= 80)
            ]
            rows.append(
                {
                    "domain": domain,
                    "a": lhs,
                    "b": rhs,
                    "n": len(comparison),
                    "changed": (comparison.pulse_a != comparison.pulse_b).sum(),
                    "gained": (comparison.passed_a & ~comparison.passed_b).sum(),
                    "lost": (~comparison.passed_a & comparison.passed_b).sum(),
                    "both": delta("slip_mm").count(),
                    "delta_mm": delta("slip_mm").mean(),
                    "median_mm": delta("slip_mm").median(),
                    "sustained_same": len(same),
                    "sustained_delta_mm": delta("slip_mm", same).mean(),
                    "margin_delta_mm": delta("margin_mm").mean(),
                }
            )
    results = pd.DataFrame(rows)
    results.to_csv(root / "pairs.csv", index=False, float_format="%.9f")
    print(results[results.domain == "combined"].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
