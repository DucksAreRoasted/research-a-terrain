"""Score on a per-root basis. Do not count bootstrap replicas as trials."""

import numpy as np
import pandas as pd
from m714_report import ROOT, SEEDS, delta, feasible

OUT = ROOT.parent / "m715"
HELD = (7151, 7152, 7153)


def results(folder, seeds):
    rows = []
    for seed in seeds:
        d = pd.read_csv(folder / f"roots_{seed}.csv")
        x = np.load(folder / f"traces_{seed}.npy")
        z = np.load(folder / f"particles_{seed}.npy").swapaxes(0, 1)
        y, w, f, o = feasible(x).astype(float)
        p = feasible(z).mean(0)
        metrics = {"mj": y, "wm": w, "forced": f, "one": o, "boot": p}
        for name, values in metrics.items():
            v = values[..., 1:9]
            target = y[..., 1:9]
            d[name] = v.mean((1, 2))
            d[name + "_delta"] = delta(values)
            d[name + "_brier"] = ((v - target) ** 2).mean((1, 2))
            d[name + "_mae"] = abs(v.mean(2) - target.mean(2)).mean(1)
            d[name + "_choose"] = np.where(
                delta(values) < 0, target[:, 0].mean(1), target[:, 1].mean(1)
            )
            d[name + "_fp"] = ((v >= 0.5) & (target == 0)).sum((1, 2))
            d[name + "_fn"] = ((v < 0.5) & (target == 1)).sum((1, 2))
        d["m711"] = y[:, 1, 1:9].mean(1)
        d["sham"] = (y[:, :, 0] != y[:, :, 9]).mean(1)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def report(d):
    print("roots", len(d), "zero pulse disagreement", d.sham.mean())
    print(
        d.groupby("kind")[["mj", "wm", "boot", "wm_brier", "boot_brier"]]
        .mean()
        .round(4)
    )
    print(
        d.groupby("seed")[["wm_brier", "boot_brier", "wm_mae", "boot_mae"]]
        .mean()
        .round(4)
    )
    print("level", d[["mj", "wm", "boot", "m711", "mj_choose"]].mean().values)
    for name in ["wm", "boot", "forced", "one"]:
        sign = d.mj_delta * d[name + "_delta"]
        print(
            name,
            "brier,mae,choose",
            d[[name + k for k in ["_brier", "_mae", "_choose"]]].mean().values,
            "fp,fn",
            d[[name + k for k in ["_fp", "_fn"]]].sum().values,
            "direction",
            (sign > 0).sum(),
            (sign < 0).sum(),
            ((sign == 0) & (d.mj_delta != 0)).sum(),
        )


if __name__ == "__main__":
    for folder, seeds in [(ROOT, SEEDS), (OUT, HELD), (OUT, (7161, 7162, 7163))]:
        d = results(folder, seeds)
        d.to_csv(
            folder / ("hard_forecast.csv" if seeds[0] == 7161 else "forecast.csv"),
            index=False,
        )
        report(d)
