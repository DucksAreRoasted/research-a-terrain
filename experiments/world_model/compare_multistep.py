"""Use the frozen evaluator and verify paired starts, targets and thresholds."""

import argparse
import json

import numpy as np
import torch

from experiments.world_model.report_frozen import report_checkpoint
from experiments.world_model.rollout_frozen import OUT, evaluate_checkpoint
from experiments.world_model.train_multistep import RUN
from scripts.collect_world_model import digest


def evaluate(h):
    torch.set_num_threads(3)
    info = json.loads((RUN / "training.json").read_text())
    stage = next(s for s in info["stages"] if s["h"] == h)
    path = RUN / f"h{h}.pt"
    dest = RUN / f"h{h}"
    if digest(OUT / "epoch43.pt") != info["frozen"]:
        raise ValueError("Baseline changed")
    evaluate_checkpoint(
        path, dest, stage["sha256"], info["data"]["validation"], stage["epoch"]
    )
    with np.load(OUT / "endpoints.npz") as base, np.load(dest / "endpoints.npz") as cur:
        for field in (
            "validation_sha256",
            "start",
            "h",
            "limit",
            "terrain",
            "kind",
            "step",
            "zone",
            "actual",
            "prev_actual",
        ):
            np.testing.assert_array_equal(base[field], cur[field])
        if str(base["sha256"]) != info["frozen"]:
            raise ValueError("Baseline endpoints mismatch")
    report_checkpoint(dest, path, stage["epoch"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("horizon", type=int, choices=(2, 4, 8))
    evaluate(p.parse_args().horizon)
