"""Retrospective 2x2x2x2 WM forecast controls on fixed P3 physical outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.online.tri_analyze import returns
from scripts.online.tri_neighborhood import EDITS, SHA, load, new_model, simulate

FACTORS = [
    "base",
    "x",
    "h",
    "xh",
    "s",
    "xs",
    "hs",
    "xhs",
    "y",
    "xy",
    "hy",
    "xhy",
    "w",
    "xw",
    "hw",
    "xhw",
]


def geometry(edit, mask):
    dx, dh, dy, dw = EDITS[edit]
    return (
        dx if mask & 1 else 0,
        dh if mask & 2 else 0,
        dy if mask // 4 in (1, 2) else 0,
        dw if mask // 4 in (1, 3) else 0,
    )


@torch.no_grad()
def run(cp, actor, wm, root, dest, split):
    meta = json.loads((root / "protocol.json").read_text())
    if meta["sha256"] != SHA or meta["split"] != split:
        raise ValueError("Protocol mismatch")
    with np.load(root / "prefix.npz") as f:
        src = {k: torch.as_tensor(f[k], device="cuda") for k in f.files}
        ids = np.flatnonzero(f["keep"])
    n = len(src["keep"])
    parts = []
    for edit in ["hidden_a", "hidden_b"]:
        for mask, name in enumerate(FACTORS):
            pred = simulate(
                cp,
                actor,
                wm,
                split,
                geometry(edit, mask),
                src,
                meta["seed"],
                prediction_only=True,
            )
            if mask in (0, 7):
                original = edit if mask else "center"
                with np.load(root / f"{original}.npz") as f:
                    np.testing.assert_allclose(
                        pred["wm_reward"], f["wm_reward"], atol=2e-5, rtol=0
                    )
                    np.testing.assert_array_equal(pred["wm_failed"], f["wm_failed"])
            scores = (
                returns(pred["wm_reward"], pred["wm_failed"]).reshape(6, n)[:5, ids].T
            )
            parts.append(
                pd.DataFrame(
                    {
                        "anchor": np.repeat(ids % 6, 5),
                        "trial": np.repeat(ids // 6, 5),
                        "edit": edit,
                        "factor": name,
                        "pulse": np.tile(np.arange(5), len(ids)),
                        "wm": scores.ravel(),
                    }
                )
            )
            print(split, edit, name, flush=True)
    pd.concat(parts).to_csv(
        dest / "factor_scores.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cp, actor = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for split in ("dev", "test"):
        run(cp, actor, wm, args.root / split, args.out / split, split)
