"""Fresh layouts for the longitudinal four-origin rule selected in P21."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_a.online.dynamics import new_model
from research_a.online.wm_terrain import versions
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_neighborhood import FORK, prefix, simulate
from scripts.online.tri_origin_collect import shifted
from scripts.online.tri_resolution_collect import collect as rescore
from scripts.online.tri_shift_collect import collect as physical

BATCHES = {
    "A": [
        (1.882, 0.124, 0, 0),
        (1.912, 0.163, 0, 0),
        (1.892, 0.118, -0.041, 0.374),
        (1.902, 0.152, 0.063, 0.41),
        (1.922, 0.138, -0.082, 0.35),
        (1.872, 0.144, 0.014, 0.43),
    ],
    "B": [
        (1.898, 0.144, 0, 0),
        (1.928, 0.116, 0, 0),
        (1.918, 0.164, 0.031, 0.396),
        (1.888, 0.133, -0.061, 0.362),
        (1.878, 0.113, 0.094, 0.444),
        (1.908, 0.149, -0.018, 0.334),
    ],
}


def longitudinal(coarse, fine):
    torch.testing.assert_close(coarse.h, shifted(fine, 0, 0).h, atol=0, rtol=0)
    return {"base": coarse, **{f"p{i}0": shifted(fine, i, 0) for i in range(1, 4)}}


def pad(src):
    keep = src["keep"]
    idx = torch.arange(len(keep), device=keep.device)
    for k in range(6):
        ids = idx[k::6]
        valid = ids[keep[ids]]
        if not len(valid):
            raise ValueError("Empty template")
        idx[ids[~keep[ids]]] = valid[0]
    return {k: v.index_select(1 if k == "photos" else 0, idx) for k, v in src.items()}


@torch.no_grad()
def collect(path, root):
    cp, actor = load(path)
    assert versions(cp["config"]) == ("g1", "g1")
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    ref, out = root / "physical", root / "scores"
    root.mkdir(parents=True, exist_ok=False)
    ref.mkdir()
    out.mkdir()
    for split, templates in BATCHES.items():
        folder = root / split
        folder.mkdir()
        seed = 2201 if split == "A" else 2202
        torch.manual_seed(seed)
        meta = {
            "split": split,
            "templates": templates,
            "seed": seed,
            "fork": FORK,
            "sha256": SHA,
            "trials": 24,
            "shifts_cm": [0, -2, 2, -1, 1],
            "origins_cm": [0, 1, 2, 3],
        }
        (folder / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
        src = prefix(cp, actor, templates, 144, seed)
        print(
            split, src["keep"].sum().item(), src["clearance"].min().item(), flush=True
        )
        meta["eligible"] = src["keep"].tolist()
        meta["clearance"] = src["clearance"].tolist()
        (folder / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
        src = pad(src)
        np.savez_compressed(
            folder / "prefix.npz", **{k: v.cpu().numpy() for k, v in src.items()}
        )
        z = simulate(cp, actor, wm, templates, "center", src, seed)
        np.savez_compressed(folder / "center.npz", **z)
        for repeat in (0, 1):
            for cm in meta["shifts_cm"]:
                physical(cp, wm, root, ref, split, cm, repeat)
        rescore(cp, wm, root, ref, out, split, variants=longitudinal)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    collect(args.checkpoint, args.root)
