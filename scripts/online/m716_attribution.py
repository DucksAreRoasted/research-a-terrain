"""Remove groups from the locked score without refitting. Not causal attribution."""

import numpy as np
import pandas as pd
from m716_data import EARLY, HARD
from m716_rank import ROOT, auc, dataset


def groups():
    common = ["outcome", "outcome", "outcome", "load"]
    block = [
        "outcome",
        "outcome",
        "motion",
        "motion",
        "motion",
        "motion",
        "tilt",
        "tilt",
    ] + ["load"] * 6
    return np.array((common + 4 * block) * 2)


def ablate(seeds):
    with np.load(ROOT / "top.npz") as state:
        assert state["mode"].item() == "ensemble"
        w = state["weights"]
    data = [dataset(ROOT, i) for i in seeds]
    features = np.concatenate([x["ensemble"][:, 1] for x, _, _ in data])
    label = np.concatenate([y[:, 1] for _, y, _ in data])
    g = groups()
    out = []
    for name in ["none", "load", "tilt", "motion", "outcome", "spread", "mean"]:
        mask = {"spread": np.arange(len(g)) < 60, "mean": np.arange(len(g)) >= 60}.get(
            name, g != name
        )
        pred = features @ (mask * w)
        passed = label[np.arange(len(label)), pred.argmax(1)]
        out.append([name, passed.sum(), np.nanmean(auc(pred, label))])
    return pd.DataFrame(out, columns=["disabled", "passed", "auc"])


if __name__ == "__main__":
    for name, seeds in [("hard", HARD), ("early", EARLY)]:
        d = ablate(seeds)
        d.to_csv(ROOT / f"{name}_ablation.csv", index=False)
        print(name, d)
