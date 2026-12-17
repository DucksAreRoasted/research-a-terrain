"""Calibration routes only. When does the gate first see failure risk?"""

import numpy as np
import pandas as pd
import torch
from m718_route import load as old_load
from m719_train import CAL, ROOT, load, tensor


@torch.no_grad()
def timing():
    old, margin = old_load()
    model = load()
    z = np.load(ROOT / f"gate_{CAL}.npz")
    x = tensor(z["x"])
    v = old(x[:, :377])
    d = pd.DataFrame(
        {
            "lane": z["lane"],
            "lead": z["stop"][z["lane"]] - z["t"],
            "failed": z["failed"][z["lane"]],
            "old": (v.amax(1) - v[:, 0] > margin).cpu().numpy(),
            "new": (model.gate(x).flatten() > model.threshold).cpu().numpy(),
        }
    )
    a = d[d.failed & (d.lead <= 80)].copy()
    a["seconds"] = pd.cut(a.lead, [0, 8, 16, 25, 40, 55, 65, 80])
    r = a.groupby("seconds", observed=True)[["old", "new"]].mean()
    print(r)
    r.to_csv(ROOT / "timing_calibration.csv")
    first = a[a.new].groupby("lane").lead.max()
    print(
        "failure lanes",
        a.lane.nunique(),
        "any",
        len(first),
        "first warning s",
        first.median() * 0.02,
        "after 16 ticks or none",
        a.lane.nunique() - (first >= 16).sum(),
    )


if __name__ == "__main__":
    timing()
