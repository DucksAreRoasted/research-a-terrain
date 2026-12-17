"""Independent seeds for full unassisted runs without saving large observations."""

import gc

import torch
from m711_bank import ROOT, collect
from m711_report import compare

SEEDS = [(17, 7115), (19, 7116), (17, 7117), (19, 7118)]
if __name__ == "__main__":
    weights = torch.load(ROOT / "distill.pt", map_location="cpu", weights_only=True)[
        "ema"
    ]
    for row, seed in SEEDS:
        source = ("test", row, seed)
        for tag, state in [("baseline", None), ("distill", weights)]:
            gc.collect()
            torch.cuda.empty_cache()
            collect(source, weights=state, tag=tag)
    compare("distill", [s for _, s in SEEDS], name="independent")
