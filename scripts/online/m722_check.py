"""Verify held-out pairs, shadow decisions, regression windows and speed."""

import sys

import numpy as np
import pandas as pd
import torch
from m720_report import ROOT, report
from m720_train import samples

from research_a.online.progress import load_progress


@torch.no_grad()
def check():
    version = sys.argv[1]
    first = {"m722": 7241, "m723": 7251}[version]
    paths = sorted(ROOT.glob(f"{version}_????_?.csv"))
    assert len(paths) == 8
    routes = pd.concat([pd.read_csv(p) for p in paths])
    assert set(routes.seed) == set(range(first, first + 8))
    assert routes.groupby(["model", "seed", "kind"]).size().eq(24).all()
    assert routes.groupby(["seed", "lane"]).model.nunique().eq(2).all()
    assert not (routes.passed & routes.fail).any()
    assert (routes.ticks[~(routes.passed | routes.fail)] == 1050).all()
    report(version)
    audit = pd.concat([pd.read_csv(ROOT / ("audit_" + p.name)) for p in paths])
    assert len(audit) == 1152
    print("shadow", audit.sum().to_dict())
    keys = ["seed", "rep", "lane", "kind"]
    active = routes.loc[routes.model == version].reset_index(drop=True)
    active = active.merge(
        routes.loc[routes.model == "base"],
        on=keys,
        suffixes=("", "_base"),
        validate="one_to_one",
    )
    active["applied"] = active.delta > 0
    active["gain"] = active.passed.astype(int) - active.passed_base.astype(int)
    active["saved"] = active.passed & ~active.passed_base
    active["lost"] = active.passed_base & ~active.passed
    assert (active.lane.to_numpy() == np.tile(np.arange(144), 8)).all()
    paired = pd.concat([active, audit.reset_index(drop=True)], axis=1)
    paired.to_csv(ROOT / f"{version}_paired.csv", index=False)
    print(paired.groupby(["kind", "applied"]).gain.agg(["size", "sum"]))
    print(
        paired.groupby("kind")[
            ["saved", "lost", "applied", "normal", "unneeded", "large"]
        ]
        .sum()
        .to_string()
    )
    print("no correction", paired[~paired.applied][["saved", "lost"]].sum().to_dict())
    print("by batch order", paired.groupby("rep").gain.sum().to_dict())
    for kind, rows in paired.groupby("kind"):
        maps = rows.groupby("seed").gain.mean().to_numpy()
        boot = np.random.default_rng(723).choice(maps, (20000, len(maps))).mean(1)
        print(
            kind,
            "paired change in points",
            np.round(
                100 * np.array([maps.mean(), *np.quantile(boot, [0.025, 0.975])]), 2
            ),
        )
    print(
        "shadow fractions",
        audit.proposed.sum() / audit.viable.sum(),
        audit.unneeded.sum() / audit.normal.sum(),
        audit.large.sum() / audit.normal.sum(),
    )
    x, y = samples(7214)
    for tag in ("m720", version):
        model = load_progress(ROOT, "cpu", tag)
        active = model(torch.tensor(x)).numpy() > 0
        print(
            tag, "7214 recall FPR", active[y > 0.055].mean(), active[y <= 0.055].mean()
        )
    w = pd.read_csv(ROOT / f"windows_{version}.csv")
    assert len(w) == 355
    for label, d in w.groupby(w.window.fillna(-1)):
        print(
            "window",
            label,
            len(d),
            d[["base", "placebo", "student", "intervene"]].sum().to_dict(),
        )
        for name in ("student", "placebo"):
            print(
                name,
                "won, lost, won with actual correction",
                (~d.base & d[name]).sum(),
                (d.base & ~d[name]).sum(),
                (~d.base & d[name] & d.intervene).sum() if name == "student" else 0,
            )
    danger = w[w.window.notna()]
    print("dangerous by kind")
    print(
        danger.groupby("kind")[["base", "placebo", "student", "intervene"]]
        .agg(["sum", "size"])
        .to_string()
    )
    print("timing", np.median(np.loadtxt(ROOT / "timing_ms.csv", delimiter=","), 0))


if __name__ == "__main__":
    check()
