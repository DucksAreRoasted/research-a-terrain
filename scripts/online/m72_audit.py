"""Compare physical WM rollouts on identical action sequences from M7.1-B holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from m71_data import setup
from m71b_data import OUT, SPLITS

from research_a.online.dynamics import new_model, predict
from research_a.online.multisupport import HORIZON, transfers


def ordered(events):
    # Last index encodes the takeover foot. Missing events sort last.
    index = torch.arange(events.shape[1] * 2, device=events.device)
    return torch.where(events.flatten(1), index, 999).sort(1).values[:, :3]


def summarize(ref, pred, load, actual, share):
    valid = ref != 999
    good = (pred != 999) & valid & (pred % 2 == ref % 2) & ((pred - ref).abs() <= 8)
    result = {
        "windows": len(ref),
        "nonfinite_windows": int((~load.isfinite()).any((1, 2)).sum()),
    }
    for i in range(3):
        result[f"switch{i + 1}"] = {
            "n": int(valid[:, i].sum()),
            "hit": int(good[:, i].sum()),
            "sequence": int(good[:, : i + 1].all(1).sum()),
            "extra": int(((pred[:, i] != 999) & ~valid[:, i]).sum()),
        }
    dominant = (actual.amax(-1) >= 100) & (actual[..., 0] != actual[..., 1])
    for lo, hi in [(0, 8), (8, 32), (32, 72)]:
        m = dominant[:, lo:hi]
        y = actual[:, lo:hi].argmax(-1)
        for name, x in [("dynamics", load), ("head", share)]:
            if x is None:
                continue
            seg = x[:, lo:hi]
            correct = (seg.argmax(-1) == y) & seg.isfinite().all(-1)
            if name == "dynamics":
                correct &= seg.amax(-1) >= 100
            result[f"{name}_{lo}_{hi}"] = float(correct[m].float().mean())
    return result


@torch.no_grad()
def audit(weights, output):
    split, rows, seed = SPLITS["holdout"]
    _, _, _, geo, _ = setup(16000, split, rows=rows, seed=seed)
    cp = torch.load(weights, map_location="cpu", weights_only=True)
    model = new_model("cuda", cp["config"]).eval()
    model.load_state_dict(cp["model"], strict=True)
    with np.load(OUT / "holdout_16000.npz") as z:
        data = {
            k: torch.as_tensor(z[k], device="cuda")
            for k in ["raw", "prev", "target", "active", "force", "pos"]
        }
        kinds = z["kinds"][:6].tolist()
    t, j = (data["active"][HORIZON - 1 :]).nonzero().T
    x = data["pos"][t, j, 0]
    ok = (t >= 3) & (t % 20 == 3) & (x >= 1.6) & (x < 6.4)
    t, j = t[ok], j[ok]
    ix = t[:, None] + torch.arange(HORIZON, device="cuda")
    prefix = data["force"][
        t[:, None] + torch.arange(-3, 0, device="cuda"), j[:, None], :, 2
    ]
    actual = data["force"][ix, j[:, None], :, 2]
    forces = []
    support = [] if cp["config"].get("wm_multi_support") else None
    predict(
        model,
        geo,
        data["raw"][t, j],
        data["target"][ix, j[:, None]],
        data["prev"][t, j],
        forces=forces,
        support=support,
    )
    load = torch.stack(forces, 1)[..., 2]
    ref = ordered(transfers(prefix, actual))
    pred = ordered(transfers(prefix, load))
    result = {}
    for i, kind in enumerate(kinds + ["all"]):
        m = (j % 6 == i) if i < 6 else torch.ones_like(j, dtype=torch.bool)
        share = support[0].reshape(-1, HORIZON, 4)[m, :, :2] if support else None
        result[kind] = summarize(ref[m], pred[m], load[m], actual[m], share)
    print(result["all"])
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.weights, args.output)
