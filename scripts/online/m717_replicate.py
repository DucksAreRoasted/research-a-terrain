"""Locked 45-step hybrid check on four new procedural maps, with independent scoring."""

import gc

import torch
from m714_fork import run
from m715_recovery import capture
from m717_eval import ROOT, report

SEEDS = (7201, 7202, 7203, 7204)
LEVELS = (0.96, 0.98, 0.99, 0.97)


def simulate(seeds, levels, name):
    for seed, d in zip(seeds, levels, strict=True):
        source = ("unseen", d, seed)
        if not (ROOT / f"{seed}.npz").exists():
            capture(source, directory=ROOT)
        # Score candidates first, then independently simulate all actions for labels.
        for tag, preview in [("preview45", 45), ("traces", 0)]:
            if not (ROOT / f"{tag}_{seed}.npy").exists():
                gc.collect()
                torch.cuda.empty_cache()
                run(source, directory=ROOT, preview=preview)
    report(ROOT, seeds, name, preview=45)


if __name__ == "__main__":
    simulate(SEEDS, LEVELS, "replicate")
    from m717_audit import audit

    audit("replicate", 45)
