"""Independent sealed map suites. No evaluator reads these during model fitting."""

import gc
from pathlib import Path

import torch
from m714_fork import run
from m715_holdout import capture as early
from m715_recovery import capture as hard

ROOT = Path("results/btp/m716")
HARD = (7171, 7172, 7173, 7174)
EARLY = (7181, 7182, 7183)
if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for seeds, levels, capture in [
        (HARD, (0.96, 0.98, 0.99, 0.97), hard),
        (EARLY, (0.93, 0.96, 0.99), early),
    ]:
        for group, (seed, level) in enumerate(zip(seeds, levels, strict=True)):
            source = ("unseen", level, seed)
            if not (ROOT / f"{seed}.npz").exists():
                capture(source, directory=ROOT, lane_group=group)
            for n, tag in [(0, "traces"), (12, "particles")]:
                if not (ROOT / f"{tag}_{seed}.npy").exists():
                    gc.collect()
                    torch.cuda.empty_cache()
                    run(source, directory=ROOT, particles=n)
