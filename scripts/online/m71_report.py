"""Audit paired labels, separate overoptimism from physical termination."""

import json

import numpy as np
import pandas as pd
from m71_data import OUT, STEPS
from m71_eval import MODES, D


def summarize(d):
    out = {
        "n": len(d),
        "unsafe": int((1 - d.mjSafe).sum()),
        "terminal": int(d.mjFall.sum()),
    }
    for m in MODES:
        err = d[m + "Err"]
        out[m] = int(err.sum())
        out[m + "Optimistic"] = int(d[m + "Optimistic"].sum())
        out[m + "MissTerminal"] = int(((d.mjFall == 1) & (d[m + "Fall"] == 0)).sum())
        out[m + "SafeTerminal"] = int(((d.mjFall == 1) & (d[m + "Safe"] == 1)).sum())
        out[m + "C3error"] = int((d.mjC3 != d[m + "C3"]).sum())
        out[m + "Kerror"] = int((d.mjK != d[m + "K"]).sum())
    out["fixed"] = int(((d.originalErr == 1) & (d.jointErr == 0)).sum())
    out["new"] = int(((d.originalErr == 0) & (d.jointErr == 1)).sum())
    return out


def main():
    for step in STEPS:
        with (
            np.load(OUT / f"train_{step}.npz") as a,
            np.load(OUT / f"test_{step}.npz") as b,
        ):
            assert not set(a["seeds"]) & set(b["seeds"])
    data = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("eval_*.csv"))])
    reg = data.query("case!='test'")
    h = data.query("case=='test'")
    ref = pd.read_csv(D / "roll.csv")
    cols = ["case", "trial", "arm"]
    match = reg.merge(ref[cols + ["mjSafe", "closedSafe"]], on=cols, validate="1:1")
    assert len(match) == len(ref) == len(reg)
    assert (match.mjSafe_x == match.mjSafe_y).all() and (
        match.originalSafe == match.closedSafe
    ).all()
    assert data.mjK.all() and not h.duplicated(["step", "j", "t"]).any()
    reg = reg.query("arm!=2")
    reg.groupby(["case", "arm"])[["mjSafe"] + [m + "Safe" for m in MODES]].sum().to_csv(
        OUT / "regression.csv"
    )
    table = pd.DataFrame(
        {
            **{k: summarize(g) for k, g in h.groupby("kind")},
            **{k: summarize(g) for k, g in h.groupby("step")},
            "test": summarize(h),
            "regression": summarize(reg),
        }
    ).T
    table.to_csv(OUT / "outcomes.csv")
    print(table.to_string())
    errors = pd.read_csv(OUT / "contact_errors.csv")
    errors.groupby(["kind", "mode"])[
        ["impulse", "angular_impulse", "linear", "angular", "relative", "hip"]
    ].median().to_csv(OUT / "contacts_by_terrain.csv")
    speed = []
    for step in STEPS:
        for m in MODES[1:]:
            rec = json.loads((OUT / f"{m}_{step}.json").read_text())
            speed.append(
                {
                    k: rec[k]
                    for k in ["step", "mode", "median8", "p958", "strikes", "windows"]
                }
            )
    pd.DataFrame(speed).to_csv(OUT / "speed.csv", index=False)
    print("episodes", h.groupby(["j", "step"]).ngroups)
    # Resample whole terrain tiles, retaining all commands and checkpoints.
    z = (
        h.groupby(["kind", "row"])
        .agg(n=("t", "size"), a=("originalErr", "sum"), b=("jointErr", "sum"))
        .to_numpy()
    )
    boot = z[np.random.default_rng(71).integers(len(z), size=(10000, len(z)))].sum(1)
    print(
        "tile bootstrap pp",
        np.percentile(100 * (boot[:, 2] - boot[:, 1]) / boot[:, 0], [2.5, 97.5]),
    )


if __name__ == "__main__":
    main()
