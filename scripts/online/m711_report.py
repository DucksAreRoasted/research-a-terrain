"""Compare retrospective recoveries and autonomous whole episodes separately."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/btp/m711")
KINDS = [
    "random_rough",
    "stairs",
    "gaps",
    "stepping_stones",
    "random_boxes",
    "slopes_ridges",
]


def teacher():
    d = pd.concat(
        [pd.read_csv(ROOT / f"{i}.proposals.csv") for i in (7113, 7114)],
        ignore_index=True,
    )
    assert d.groupby(["seed", "lane"]).before.nunique().eq(5).all()
    d["kind"] = np.array(KINDS)[d.lane % 6]
    d["rand_mean"] = (d.random + d.opposite) / 2
    cols = ["zero", "p12", "n12", "p30", "n30", "rand_mean"]
    group = d.groupby(["seed", "lane"])[cols].mean()
    print("holdout", len(group), "episodes", len(d), "onsets")
    print(d.groupby("kind")[cols].mean().round(2))
    print(d[cols].mean())
    print("at cap", (d[cols[:-1]] == 145).sum())
    print("random at cap", d.random.eq(145).sum(), d.opposite.eq(145).sum())
    rng = np.random.default_rng(711)
    ids = rng.integers(len(group), size=(10000, len(group)))
    for col in ["zero", "n30", "rand_mean"]:
        delta = (group.p30 - group[col]).to_numpy() * 0.02
        print(
            "p30 vs",
            col,
            delta.mean(),
            np.quantile(delta[ids].mean(1), [0.025, 0.975]),
            (delta > 0).sum(),
            (delta < 0).sum(),
        )
    group.to_csv(ROOT / "episode_score.csv")


def outcomes(path):
    with np.load(path) as d:
        active = d["active"]
        passed = (d["passed"] & active).any(0)
        fail = (d["bad"] & active).any(0)
        n = len(passed)
        assert list(d["kinds"]) == KINDS
        return pd.DataFrame(
            {
                "lane": np.arange(n),
                "kind": np.array(KINDS)[np.arange(n) % 6],
                "task": d["route"][:, 9].astype(int),
                "passed": passed,
                "fail": fail,
                "timeout": ~(passed | fail),
            }
        )


def compare(tag, seeds, name=None):
    df = pd.concat(
        [
            outcomes(ROOT / f"{seed}.npz")
            .merge(
                outcomes(ROOT / f"{tag}_{seed}.npz"),
                on=["lane", "kind", "task"],
                validate="one_to_one",
            )
            .assign(seed=seed)
            for seed in seeds
        ]
    )
    print(tag, len(df))
    cols = ["passed_x", "passed_y", "fail_x", "fail_y", "timeout_x", "timeout_y"]
    print(df.groupby("kind")[cols].sum())
    print(df.groupby("task")[cols].sum())
    print(df[cols].sum())
    df = df.reset_index(drop=True)
    print(pd.crosstab(df.passed_x, df.passed_y))
    df.to_csv(ROOT / f"{name or tag}_summary.csv", index=False)


if __name__ == "__main__":
    teacher()
    compare("distill", [7113, 7114])
