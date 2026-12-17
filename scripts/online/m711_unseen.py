"""Three disjoint procedural maps with new difficulty levels and routing seeds."""

import gc

import torch
from m711_bank import ROOT, collect
from m711_report import compare

LEVELS = [(0.93, 7119), (0.96, 7120), (0.99, 7121)]
if __name__ == "__main__":
    weights = torch.load(ROOT / "distill.pt", map_location="cpu", weights_only=True)[
        "ema"
    ]
    for d, seed in LEVELS:
        for tag, state in [("baseline", None), ("distill", weights)]:
            gc.collect()
            torch.cuda.empty_cache()
            collect(("unseen", d, seed), weights=state, tag=tag)
    compare("distill", [seed for d, seed in LEVELS], name="unseen")
