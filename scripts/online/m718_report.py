"""Keep teacher imitation, short physical outcomes, and whole routes separate."""

import numpy as np
import pandas as pd
import torch
from m716_rank import auc
from m717_eval import choose, feasible
from m718_route import ROOT, TEST, load
from scipy.stats import binomtest


@torch.no_grad()
def windows():
    model, margin = load()
    rows = []
    for _, _, seed in TEST:
        d = pd.read_csv(ROOT / f"roots_{seed}.csv")
        x = np.load(ROOT / f"inputs_{seed}.npz")["x"]
        pred = model(torch.tensor(x, device="cuda")).cpu().numpy()
        teacher = choose(np.load(ROOT / f"preview45_{seed}.npy")[:, :, 1, :9])[0]
        sim = np.load(ROOT / f"traces_{seed}.npy")
        y = feasible(sim[:, 0, :, 1, :9])
        d["base"] = y[:, 0].astype(int)
        d["random"] = y.mean(1)
        d["best"] = y.max(1).astype(int)
        d["agreement"] = teacher.argmax(1) == pred.argmax(1)
        d["gain"] = pred.max(1) - pred[:, 0]
        d["teacher_gap"] = teacher.max(1) - teacher[:, 0]
        for k, v in [("teacher", teacher), ("student", pred), ("gated", pred)]:
            pick = v.argmax(1)
            if k == "gated":
                pick = np.where(d.gain > margin, pick, 0)
            d[k + "_pick"] = pick
            d[k] = y[np.arange(len(y)), pick].astype(int)
            d[k + "_auc"] = auc(v, y)
        rows.append(d)
    a = pd.concat(rows, ignore_index=True)
    a.to_csv(ROOT / "windows.csv", index=False)
    cols = ["base", "teacher", "student", "gated", "best", "random"]
    print(a.groupby(["split", "kind"])[cols].sum().round(2))
    print(a.groupby("split")[cols].sum())
    for split, r in a.groupby("split"):
        print(
            split,
            len(r),
            "eligible",
            r.student_auc.count(),
            "agreement,auc",
            r[["agreement", "student_auc", "teacher_auc"]].mean().to_numpy(),
            "strong agreement",
            r[r.teacher_gap > 0.1].agreement.mean(),
        )
        print(
            "teacher rescues",
            r.query("base==0 and teacher==1")[["student", "gated"]].agg(
                ["count", "sum"]
            ),
        )
        print("gated changes", (r.gated_pick > 0).sum())


def routes():
    rows = []
    for _, _, seed in TEST:
        a, b = [pd.read_csv(ROOT / f"{k}_{seed}.csv") for k in ["base", "student"]]
        d = a.merge(
            b,
            on=["seed", "lane", "kind"],
            validate="one_to_one",
            suffixes=("_base", "_student"),
        )
        assert len(d) == 144
        rows.append(d)
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(ROOT / "routes.csv", index=False)
    cols = [
        "passed_base",
        "passed_student",
        "fail_base",
        "fail_student",
        "timeout_base",
        "timeout_student",
        "pulses",
    ]
    print(t.groupby("kind")[cols].sum().to_string())
    print(t.groupby("seed")[cols].sum().to_string())
    print(t[cols].sum())
    a = (~t.passed_base & t.passed_student).sum()
    b = (t.passed_base & ~t.passed_student).sum()
    print(
        "wins/losses",
        a,
        b,
        binomtest(a, a + b).pvalue if a + b else 1,
        "triggered lanes",
        (t.pulses > 0).sum(),
    )
    print(pd.crosstab(t.pulses > 0, t.passed_base != t.passed_student))


if __name__ == "__main__":
    windows()
    routes()
