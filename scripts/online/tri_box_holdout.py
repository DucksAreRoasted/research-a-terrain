"""P27: test fixed scoring horizons on new unshifted box layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_a.online.dynamics import new_model
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_neighborhood import FORK, prefix, simulate
from scripts.online.tri_origin_closed import Landing, predict
from scripts.online.tri_origin_holdout import pad
from scripts.online.tri_probe import forecast

LAYOUTS = {
    "C": [
        (1.903, 0.121, -0.035, 0.386),
        (1.917, 0.145, 0.075, 0.352),
        (1.896, 0.158, -0.090, 0.427),
        (1.932, 0.137, 0.021, 0.369),
        (1.883, 0.114, 0.082, 0.408),
        (1.925, 0.162, -0.056, 0.341),
    ],
    "D": [
        (1.915, 0.128, 0.043, 0.435),
        (1.891, 0.155, -0.076, 0.358),
        (1.929, 0.119, 0.097, 0.378),
        (1.909, 0.148, -0.023, 0.404),
        (1.886, 0.160, 0.058, 0.346),
        (1.921, 0.134, -0.087, 0.391),
    ],
}
TRIALS = 48


def extended(sensor, e, geo, actor, wm, hist, scan, pulse):
    return predict(
        sensor,
        e,
        geo,
        actor,
        wm,
        hist,
        scan,
        torch.cat([pulse, torch.zeros_like(pulse)]),
    )


@torch.no_grad()
def run(path, out):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    for split, templates in LAYOUTS.items():
        seed = {"C": 2701, "D": 2702}[split]
        torch.manual_seed(seed)
        n = 6 * TRIALS
        src = prefix(cp, actor, templates, n, seed)
        meta = {
            "seed": seed,
            "templates": templates,
            "trials": TRIALS,
            "eligible": src["keep"].tolist(),
            "clearance": src["clearance"].tolist(),
            "sha256": SHA,
            "fork": FORK,
        }
        (out / f"{split}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(split, sum(meta["eligible"]), flush=True)
        src = pad(src)
        np.savez_compressed(
            out / f"{split}_prefix.npz", **{k: v.cpu().numpy() for k, v in src.items()}
        )
        for repeat in (0, 1):
            order = np.roll(np.arange(n).reshape(-1, 6), repeat, axis=0).ravel()
            batch = {
                k: v.index_select(
                    1 if k == "photos" else 0, torch.as_tensor(order, device=v.device)
                )
                for k, v in src.items()
            }
            undo = np.argsort((order[None, :] + np.arange(6)[:, None] * n).ravel())
            z = simulate(
                cp,
                actor,
                wm,
                templates,
                "center",
                batch,
                seed,
                observer=Landing(),
                followup=192,
                predictor=forecast if repeat else extended,
            )
            data = {
                k: v[:, undo]
                for k, v in z.items()
                if k in ("reward", "failed", "load", "slip", "upright", "x")
                or k.endswith(("_failed", "_reward"))
            }
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ValueError("Nonfinite trace")
            np.savez_compressed(out / f"{split}_{repeat}.npz", **data)
            print(split, repeat, "saved", flush=True)
            del z, data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
