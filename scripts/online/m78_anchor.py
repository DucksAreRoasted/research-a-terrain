"""Keep the original response midpoint and test all variants on additional tiles."""

import gc
import json

import pandas as pd
import torch
from m78_data import ROOT, STEPS, collect, setup
from m78_regression import OUT, run_case
from m78_train import data, evaluate, new_model, run


def final(step):
    cp, _, env, geo, _ = setup(step, "test", rows=[5, 12, 18], seed=714)
    b, kinds, seeds = data(step, "holdout", env)
    import numpy as np

    for split in ("train", "test"):
        with np.load(ROOT / f"{split}_{step}.npz") as z:
            assert not set(z["seeds"]) & set(seeds)
    model = new_model("cuda", cp["config"]).eval()
    rows = []
    for mode in ("original", "absolute", "paired", "anchor"):
        model.load_state_dict(
            cp["model"]
            if mode == "original"
            else torch.load(
                ROOT / f"{mode}_{step}.pt", weights_only=True, map_location="cuda"
            )
        )
        rows.extend(evaluate(model, geo, b, kinds, mode, step))
    pd.DataFrame(rows).to_csv(ROOT / f"holdout_eval_{step}.csv", index=False)


if __name__ == "__main__":
    for step in STEPS:
        run(step, anchor=True)
        gc.collect()
        torch.cuda.empty_cache()
        collect(step, "holdout")
        final(step)
    cases = {}
    for case in sorted(
        json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"],
        key=lambda c: c["at"],
    ):
        cases.setdefault(case["case"].rsplit("_", 1)[0], case)
    for case in cases.values():
        gc.collect()
        torch.cuda.empty_cache()
        run_case(case, anchor=True)
