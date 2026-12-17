"""Balance corrections for failure and progress. Reuse fixed evaluation routes."""

import gc

import torch
from m711_bank import SOURCES, collect
from m711_confirm import SEEDS
from m711_distill import train
from m711_report import compare
from m711_unseen import LEVELS
from m712_teacher import ROOT

if __name__ == "__main__":
    state = train(progress_dir=ROOT)
    sources = (
        SOURCES[2:]
        + [("test", r, i) for r, i in SEEDS]
        + [("unseen", d, i) for d, i in LEVELS]
    )
    for split, row, seed in sources:
        gc.collect()
        torch.cuda.empty_cache()
        collect((split, row, seed), weights=state, tag="balanced")
    compare("balanced", [s[2] for s in sources])
