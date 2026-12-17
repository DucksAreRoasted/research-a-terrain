"""Episode and timing tables. Selection used discovery trials only."""

import numpy as np
import pandas as pd
from m7_events import OUT
from scipy.stats import binomtest


def tables():
    a = pd.read_csv(OUT / "anchors.csv")
    ep = pd.read_csv(OUT / "episodes.csv")
    forks = pd.read_csv(OUT / "paired.csv")
    d = pd.read_csv(OUT / "confirm.csv")
    assert len(ep) == 360 and not ep.duplicated(["step", "row", "lane"]).any()
    cols = ["C1", "C2", "C3", "C5", "load_only", "track40"]
    rates = a.groupby(["step", "kind"])[cols].agg(["mean", "count"])
    rates.to_csv(OUT / "rates.csv")
    print(a.groupby("step")[cols].mean())
    print(a.groupby(["step", "kind"])[cols].mean().round(3).to_string())
    out = []
    for key, g in d.groupby(["step", "row", "lane", "kind", "mode"]):
        b = g.pivot(index="trial", columns="arm", values="mjSafe3")
        assert b.shape == (16, 3)
        wins = (b[1] > b[0]).sum()
        losses = (b[1] < b[0]).sum()
        r = dict(zip(["step", "row", "lane", "kind", "mode"], key))
        r.update(
            t=g.t.iloc[0],
            foot=g.f.iloc[0],
            pulse=g.loc[g.arm == 1, "p"].iloc[0],
            wins=wins,
            losses=losses,
            pvalue=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        )
        for name in ["mjSafe3", "wmSafe3", "mjStable", "mjSurvive"]:
            for k, v in enumerate(g.groupby("arm")[name].sum()):
                r[name + str(k)] = int(v)
        out.append(r)
    df = pd.DataFrame(out).sort_values("pvalue")
    df["holm"] = (df.pvalue * np.arange(len(df), 0, -1)).cummax().clip(upper=1.0)
    df.to_csv(OUT / "validation.csv", index=False)
    hits = df.query("holm<.05 and wins>losses")
    print(
        hits[
            [
                "step",
                "row",
                "lane",
                "mode",
                "pulse",
                "mjSafe30",
                "mjSafe31",
                "wmSafe30",
                "wmSafe31",
                "holm",
            ]
        ]
    )
    assert (hits.mjStable0 == 16).all() and (hits.mjStable1 == 16).all()
    keys = ["step", "row", "lane"]
    fail = ep[ep.result != "pass"].copy()
    better = hits.groupby(keys)["mode"].agg("+".join).rename("confirmed_window")
    fail = fail.join(better, on=keys)
    fail["diagnosis"] = np.select(
        [fail.result == "timeout", fail.t < 0, fail.confirmed_window.notna()],
        ["timeout", "before_stable", "sensitive"],
        default="inconclusive",
    )
    fail.to_csv(OUT / "failures.csv", index=False)
    print(fail.diagnosis.value_counts())
    control = forks.query('trial==0 and p==0 and mode=="current" and fail==1')
    print(
        "fall window",
        len(control),
        (control.mjEnd <= 100).sum(),
        (control.remaining <= 100).sum(),
        (abs(control.mjEnd - control.remaining) <= 3).sum(),
    )
    print("active", a.groupby(["step", "kind"]).C3.size().sum())


if __name__ == "__main__":
    tables()
