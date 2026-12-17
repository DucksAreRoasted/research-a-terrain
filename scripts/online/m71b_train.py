"""Matched M7.1-B ablations. Reuse the identical baseline and joint runs."""

import gc

import numpy as np
import torch
from m71_train import dataset, run, setup
from m71b_data import OUT, PRIOR, STEPS

CANDIDATES = ("relative", "wrench", "retain", "risk")

if __name__ == "__main__":
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for step in STEPS:
            cp, actor, e, geo, s = setup(step, "train")
            data = dataset(step, "train")
            for mode in CANDIDATES:
                if (OUT / f"{mode}_{step}.json").exists():
                    continue
                if mode == "risk":
                    with np.load(PRIOR / f"train_{step}.npz") as z:
                        data["risk"] = torch.as_tensor(
                            (z["sole"] < 0.8) | (z["hit"] > 450), device="cuda"
                        )
                    print(
                        "risk",
                        step,
                        int(
                            (
                                data["risk"]
                                & data["strike"]
                                & data["active"][..., None]
                            ).sum()
                        ),
                        flush=True,
                    )
                run(step, cp, geo, data, mode, output_dir=OUT)
                gc.collect()
            del cp, actor, e, geo, s, data
            gc.collect()
