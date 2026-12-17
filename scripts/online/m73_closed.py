"""Replay the frozen policy with each WM in the same M7.1-B holdout worlds."""

import argparse
from pathlib import Path

import torch
from m71_eval import evaluate
from m71b_data import OUT as SOURCE
from m71b_data import SPLITS

OUT = Path("results/btp/m73")
MODES = ("original", "transfer", "action")


def load(step, cp, mode):
    if mode == "original":
        return cp["model"]
    return torch.load(OUT / f"{mode}.pt", map_location="cpu", weights_only=True)[
        "model"
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", nargs="?", type=int, default=16000, choices=(13000, 16000, 17000)
    )
    step = parser.parse_args().step
    if step != 16000:
        OUT = OUT / str(step)
    split, rows, seed = SPLITS["holdout"]
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / f"holdout_{step}.npz"
    if not path.exists():
        path.symlink_to((SOURCE / path.name).resolve())
    for row in (None, 3, 7) if step == 13000 else (None, 9):
        d = evaluate(
            step,
            row,
            modes=MODES,
            load=load,
            directory=OUT,
            name="holdout",
            split=split,
            rows=rows,
            seed=seed,
        )
        print(
            len(d),
            [
                (m, int(d[m + "Err"].sum()), int(d[m + "Optimistic"].sum()))
                for m in MODES
            ],
        )
