"""Paired first passages. Clamp unobserved crossings at the episode limit."""

import numpy as np
import pandas as pd
from m711_report import ROOT
from scipy.stats import binomtest


def main():
    summary = pd.read_csv(ROOT / "all_summary.csv")
    for k in ["passed", "fail", "timeout"]:
        x, y = summary[k + "_x"], summary[k + "_y"]
        a, b = (y & ~x).sum(), (x & ~y).sum()
        print(k, a, b, binomtest(a, a + b).pvalue)
    pairs = summary.query("kind=='stairs' and not fail_x and not fail_y")
    results = []
    for seed, g in pairs.groupby("seed"):
        for tag, col in [("", "x"), ("distill_", "y")]:
            with np.load(ROOT / f"{tag}{seed}.npz") as z:
                ids = g.lane.to_numpy()
                x = (z["position"] if "position" in z else z["raw"])[:, ids, 0] - z[
                    "origins"
                ][ids, 0]
                for j, idx in enumerate(ids):
                    duration = z["active"][:, idx].sum()
                    marks = [0]
                    for end in (1.6, 3.4, 4.6, 6.4):
                        reached = np.flatnonzero(x[:duration, j] >= end)
                        marks.append(reached[0] if len(reached) else duration)
                    marks.append(duration)
                    results.append(
                        [
                            seed,
                            idx,
                            col,
                            int(g.iloc[j].task),
                            *np.diff(marks) * 0.02,
                            duration * 0.02,
                            x[duration - 1, j],
                            x[duration - 1, j] - x[duration - 101, j],
                            *marks[1:5],
                        ]
                    )
    df = pd.DataFrame(
        results,
        columns=[
            "seed",
            "lane",
            "model",
            "task",
            "approach",
            "up",
            "platform",
            "down",
            "exit",
            "elapsed",
            "end_x",
            "last_2s",
            "a",
            "b",
            "c",
            "d",
        ],
    )
    df.to_csv(ROOT / "stairs.csv", index=False)
    print(len(pairs))
    cols = ["approach", "up", "platform", "down", "exit", "elapsed"]
    print(df.groupby("model")[cols].mean())
    print(df.groupby(["model", "task"])[cols].mean().round(3))
    for k in ["a", "b", "c", "d"]:
        wide = df.pivot(index=["seed", "lane"], columns="model", values=k)
        both = wide[wide.max(axis=1) < 1050]
        print(
            k,
            len(both),
            ((both.y - both.x) * 0.02).mean(),
            (wide < 1050).sum().to_list(),
        )
    wide = df.pivot(index=["seed", "lane"], columns="model", values="up")
    print("delta ascent", (wide.y - wide.x).quantile([0, 0.1, 0.5, 0.9, 1]))
    print(df.query("elapsed>=21").groupby("model")[["last_2s", "end_x"]].median())


if __name__ == "__main__":
    main()
