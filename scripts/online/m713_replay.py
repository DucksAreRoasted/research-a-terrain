"""Repeat both policies to quantify simulator variation at identical initial states."""

import gc

import torch
from m713_blind import BLIND
from m713_route import ROOT, collect

if __name__ == "__main__":
    weights = torch.load(ROOT / "routed.pt", map_location="cpu", weights_only=True)[
        "recovery"
    ]
    for s in BLIND:
        gc.collect()
        torch.cuda.empty_cache()
        for tag, state in [("recheck6", None), ("recheck711", weights)]:
            collect(s, weights=state, tag=tag, capture_dir=ROOT)
    from m713_report import report

    report(BLIND, "repeat")
