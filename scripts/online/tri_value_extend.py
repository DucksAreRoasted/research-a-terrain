"""Check whether a terminal value shared at step 32 favors longer imagination."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.online.tri_value_collect import archive, setup, trace
from scripts.online.tri_value_report import diagnostics, groups, save, total


def valid(fall, timeout, push):
    # After an absorbing failure no later pushes, timeouts or rewards count.
    prior = np.zeros_like(fall)
    prior[:, 1:] = np.logical_or.accumulate(fall[:, :-1], 1)
    bad = push.copy()
    bad[:, 0] = False
    return ~((timeout | bad) & ~prior).any(1)


@torch.no_grad()
def run(path, out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cp, d = archive(path)
    start = cp["restart"]["replay"]["count"] - len(d["state"])
    _, geo, reward, critic, wm = setup(cp)
    d = {k: v.cuda() for k, v in d.items()}
    u = pd.read_csv(out / "windows.csv.gz")
    rows = []
    for horizon in (64, 96):
        m = u[u.changed & (u.tick - start + horizon <= len(d["state"]))].copy()
        i = torch.tensor(m.tick.to_numpy() - start, device="cuda")
        w = torch.tensor(m.world.to_numpy(), device="cuda")
        x = trace(d, i, w, geo, reward, critic, wm, horizon, False)
        ix = i[:, None] + torch.arange(horizon, device="cuda")
        fall, timeout, push = (
            d[k][ix, w[:, None]].cpu().numpy()
            for k in ("fallen", "timeout", "impulse_velocity")
        )
        ok = valid(fall, timeout, push.any(-1))
        for kind, slot in [("fixed", 0), ("logged", 1)]:
            y = x[:, :, slot]
            ref32 = total(y, 32, ~fall)
            ref = total(y, horizon, ~fall)
            delta = abs(ref32 - m["full" if slot == 0 else "full_logged"].to_numpy())
            print(
                "replay check",
                horizon,
                kind,
                delta.max(),
                (delta > 1e-5).sum(),
                flush=True,
            )
            np.testing.assert_allclose(delta, 0, atol=1e-4)
            a = m[ok].copy()
            a["reference"] = ref[ok]
            a["reference32"] = ref32[ok]
            a["horizon"] = horizon
            a["mode"] = kind
            a["fell"] = fall[ok].any(1)
            for arm in ["old", "new"]:
                a[arm + "_error"] = a[arm + "_total"] - a.reference
            a["diff"] = a.new_error.abs() - a.old_error.abs()
            a["diff32"] = (a.new_total - a.reference32).abs() - (
                a.old_total - a.reference32
            ).abs()
            rows.append(a)
    df = pd.concat(rows, ignore_index=True)
    save(df, out / "extended.csv.gz")
    table = []
    for (mode, horizon), g in df.groupby(["mode", "horizon"]):
        for family, m in groups(g):
            table.append(
                {
                    "mode": mode,
                    "horizon": horizon,
                    "family": family,
                    **diagnostics(m, "diff"),
                    "change32": m.diff32.mean(),
                    "old_mae": m.old_error.abs().mean(),
                    "new_mae": m.new_error.abs().mean(),
                    "old_bias": m.old_error.mean(),
                    "new_bias": m.new_error.mean(),
                    "falls": m.fell.sum(),
                }
            )
    save(pd.DataFrame(table), out / "extended.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.path, args.out)
