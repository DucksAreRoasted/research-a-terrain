"""P28: match P1 course windows, freezing all decisions before scoring against physics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research_a.online.dynamics import new_model
from scripts.online.tri_analyze import returns
from scripts.online.tri_branches import TICKS, branch
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_origin_closed import predict


@torch.no_grad()
def collect(path, root, out):
    meta = json.loads((root / "factor/protocol.json").read_text())
    if meta["sha256"] != SHA:
        raise ValueError("Unexpected checkpoint")
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    for row in [1, 3, 5, 7, 9]:
        with np.load(root / "factor" / f"row{row}.npz") as f:
            source = dict(f)
        kinds, keep, pred = branch(
            cp, actor, wm, row, meta["seed"], source, TICKS, forecast_only=predict
        )
        with np.load(root / "branches" / f"row{row}_150.npz") as z:
            np.testing.assert_array_equal(keep, z["keep"])
            np.testing.assert_array_equal(z["ticks"], np.repeat(TICKS, 24))
            np.testing.assert_array_equal(z["lanes"], np.tile(np.arange(24), 5))
            for field in ("wm_reward", "wm_target", "wm_failed"):
                np.testing.assert_allclose(pred[field], z[field], atol=2e-5, rtol=0)
            n = len(keep)
            d = pd.DataFrame(
                {
                    "row": row,
                    "kind": np.array(kinds)[z["lanes"] % 6],
                    "trial": z["lanes"] // 6,
                    "tick": z["ticks"],
                }
            )
            for name in ("wm", "p10", "p20", "p30", "physical"):
                src, key = (z, "") if name == "physical" else (pred, name + "_")
                v = returns(src[key + "reward"], src[key + "failed"]).reshape(6, n)
                v -= v[:1].copy()
                if name != "physical":
                    np.testing.assert_allclose(v[-1], 0, atol=2e-5)
                for i in range(6):
                    d[f"{name}_{i}"] = v[i]
            d = d[keep].reset_index(drop=True)
            old = pd.read_csv(root / "branches" / f"row{row}.csv")
            cols = ["row", "kind", "trial", "tick"]
            pd.testing.assert_frame_equal(d[cols], old[cols])
            np.testing.assert_array_equal(
                d[[f"wm_{i}" for i in range(5)]].to_numpy().argmax(1), old.choice
            )
            d.to_csv(out / f"row{row}.csv", index=False, float_format="%.17g")
            print(row, len(d), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["path", "root", "out"]:
        p.add_argument(k, type=Path)
    collect(**vars(p.parse_args()))
