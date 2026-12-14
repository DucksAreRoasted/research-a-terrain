"""Repeat contact simulation with frozen starts and changed batch ordering."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.online.tri_consistency import HIDDEN, returns
from scripts.online.tri_neighborhood import SHA, load, new_model, simulate


@torch.no_grad()
def run(cp, wm, actor, folder, out):
    meta = json.loads((folder / "protocol.json").read_text())
    if meta["sha256"] != SHA:
        raise ValueError("Wrong checkpoint")
    with np.load(folder / "prefix.npz") as z:
        src = {k: torch.as_tensor(z[k], device="cuda") for k in z.files}
    n = len(src["keep"])
    ids = np.flatnonzero(src["keep"].cpu().numpy())
    rows = []
    for edit in ("center", *HIDDEN):
        with np.load(folder / f"{edit}.npz") as f:
            reference = f["wm_reward"]
            original = {k: f[k] for k in ("failed", "reward", "x")}
        for rep, shift in enumerate([0, 1, 3, 7]):
            if rep == 0:
                z = original
            else:
                # Preserve world-to-tile correspondence. Change only trial order.
                rotated = {
                    k: torch.roll(v, 6 * shift, 1 if k == "photos" else 0)
                    for k, v in src.items()
                }
                data = simulate(
                    cp, actor, wm, meta["split"], edit, rotated, meta["seed"]
                )

                def undo(x, n=n, shift=shift):
                    return np.roll(x.reshape(len(x), 6, n), -6 * shift, axis=2).reshape(
                        len(x), 6 * n
                    )

                np.testing.assert_allclose(
                    undo(data["wm_reward"]), reference, atol=2e-5, rtol=0
                )
                z = {k: undo(data[k]) for k in original}
            edge = np.array([x[0] for x in meta["geometries"][edit]])[ids % 6]
            alive = ~z["failed"].any(0).reshape(6, n)[:, ids]
            passed = alive & (z["x"][-1].reshape(6, n)[:, ids] >= edge + 0.5)
            r = returns(z["reward"][:32], z["failed"][:32]).reshape(6, n)[:, ids]
            for j in range(6):
                rows.append(
                    pd.DataFrame(
                        {
                            "anchor": ids % 6,
                            "trial": ids // 6,
                            "pulse": j,
                            "edit": edit,
                            "repeat": rep,
                            "gain": r[j] - r[0],
                            "survived": alive[j].astype(int),
                            "passed": passed[j].astype(int),
                        }
                    )
                )
            print(edit, rep, passed[0].sum(), flush=True)
    pd.concat(rows).to_csv(out, index=False, float_format="%.10f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cp, actor = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    run(cp, wm, actor, args.folder, args.out)
