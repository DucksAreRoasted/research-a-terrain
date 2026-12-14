"""Longer physical follow-up from frozen P5 starts, without intervention reselection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.online.tri_support import (
    LAYOUTS,
    SHA,
    SHIFTS,
    change,
    load,
    new_model,
    simulate,
)
from scripts.online.tri_support_report import HIDDEN, KEY


@torch.no_grad()
def replay(checkpoint, folder, output):
    cp, actor = load(checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    meta = json.loads((folder / "protocol.json").read_text())
    if meta["sha256"] != SHA:
        raise ValueError("Wrong weights")
    with np.load(folder / "prefix.npz") as f:
        src = {k: torch.as_tensor(f[k], device="cuda") for k in f.files}
    n = len(src["keep"])
    records = []
    for edit in HIDDEN:
        z = simulate(
            cp,
            actor,
            wm,
            LAYOUTS,
            change(*SHIFTS[edit]),
            src,
            meta["seed"],
            followup=192,
        )
        with np.load(folder / f"{edit}.npz") as old:
            np.testing.assert_allclose(
                z["wm_reward"], old["wm_reward"], atol=2e-5, rtol=0
            )
            np.testing.assert_allclose(z["scan"], old["scan"], atol=2e-6, rtol=0)
        ids = np.arange(n * 6)
        edge = np.array(LAYOUTS)[ids % 6, 0]
        for t in (96, 128, 160, 192):
            live = ~z["failed"][:t].any(axis=0)
            passed = live & (z["x"][t - 1] >= edge + 0.5)
            cleared = passed & (z["feet"][t - 1, :, :, 0].min(axis=-1) >= edge + 0.50)
            records.append(
                pd.DataFrame(
                    {
                        "edit": edit,
                        "anchor": ids % 6,
                        "trial": ids % n // 6,
                        "pulse": ids // n,
                        "tick": t,
                        "live": live,
                        "passed": passed,
                        "cleared": cleared,
                        "progress": z["x"][t - 1] - edge,
                    }
                )
            )
        print(edit, live.sum(), passed.sum(), cleared.sum(), flush=True)
    pd.concat(records).to_csv(output / "followup.csv", index=False, float_format="%.8f")


def summarize(output):
    d = pd.read_csv(output / "followup.csv")
    choices = pd.read_csv(output / "choices.csv")
    matched = choices.merge(d, on=KEY + ["pulse"])
    if len(matched) != len(choices) * len(HIDDEN) * 4:
        raise ValueError("Missing follow-up")
    stats = matched.groupby(["tick", "rule"])[["live", "passed", "cleared"]].sum()
    stats.to_csv(output / "progress.csv")
    print(stats)
    from scripts.online.tri_support_horizon import oracle

    b = pd.read_csv(output / "branches.csv")
    observed = b[(b.domain == "combined") & (b.pulse == 0)].copy()
    observed["margin_group"] = pd.cut(observed.margin_mm, [-np.inf, 0, 30, np.inf])
    observed.groupby("margin_group", observed=True).agg(
        n=("hit", "size"),
        complete=("slip_mm", "count"),
        slip=("slip_mm", "mean"),
        impact=("impact_mm", "mean"),
        post=("post_mm", "mean"),
        loaded=("load_ms", "mean"),
        survived=("survived", "sum"),
        passed=("passed", "sum"),
    ).to_csv(output / "margin.csv", float_format="%.6f")
    key = KEY + ["pulse", "edit"]
    final = d[d.tick == 192]
    early = d[d.tick == 96]
    joined = early.merge(final, on=key, suffixes=("_96", "_192"), validate="1:1")
    joined["delayed"] = (~joined.passed_96) & joined.passed_192
    joined["regressed"] = joined.passed_96 & ~joined.passed_192
    joined.merge(choices, on=KEY + ["pulse"]).groupby("rule")[
        ["passed_96", "passed_192", "delayed", "regressed"]
    ].sum().to_csv(output / "transitions.csv")
    control = oracle(b)[key + ["source", "horizon"]].merge(d, on=key)
    control.groupby(["source", "horizon", "tick"])[
        ["live", "passed", "cleared"]
    ].sum().to_csv(output / "horizon_followup.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    replay(args.checkpoint, args.folder, args.out)
    summarize(args.out)
