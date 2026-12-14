"""Replay original and physical joint targets to isolate reward contrasts for both directions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_a.online.dynamics import new_model
from scripts.online.tri_bias import replay
from scripts.online.tri_factor import SHA, environment, load


@torch.no_grad()
def collect(cp, wm, root, out, row, seed):
    with np.load(root / "branches" / f"row{row}_150.npz") as f:
        z = dict(f)
    at = np.where(z["keep"], z["ticks"], 100)
    e, geo, _ = environment(cp, row, len(at) * 6, seed, True)
    with np.load(root / "factor" / f"row{row}.npz") as f:
        start, prev = (
            torch.as_tensor(f[k][at, z["lanes"]], device=e.device).repeat(6, 1)
            for k in ["state", "prev"]
        )
    data = {}
    terms = [k[5:] for k in z if k.startswith("real_")]
    for source, key in [("w", "wm_target"), ("forced", "target")]:
        x = replay(
            e,
            geo,
            wm,
            start,
            prev,
            torch.as_tensor(z[key], device=e.device),
            torch.as_tensor(z["contact"], device=e.device),
        )
        if source == "w":
            for field in ("reward", "feet", "failed"):
                np.testing.assert_allclose(
                    x[field], z["wm_" + field], rtol=0, atol=2e-5
                )
        for term in terms + ["failed", "reward"]:
            data[source + "_" + term] = x[term]
    np.savez_compressed(out / f"row{row}.npz", **data)
    print(row, terms, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "root", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cp, _ = load(args.path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for root in (args.root, args.root / "p2"):
        meta = json.loads((root / "factor/protocol.json").read_text())
        if meta["sha256"] != SHA:
            raise ValueError("Unknown checkpoint")
        for row in meta["rows"]:
            collect(cp, wm, root, args.out, row, meta["seed"])
