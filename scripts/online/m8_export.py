"""Export an inference-only M8 policy before online fine-tuning."""

from pathlib import Path

import torch

from research_a.online.low_step import StepActor


def export(parent, init, dest):
    cp = torch.load(parent, weights_only=True, map_location="cpu")
    if cp["round"] != 16000:
        raise ValueError("M8 distillation expects the M6 Hard 16000 parent")
    weights = torch.load(init, weights_only=True, map_location="cpu")
    policy = {k: cp[k] for k in ("round", "btp", "fpm", "fpm_active")}
    policy.update(config=dict(cp["config"], m8=True), ema=weights["actor"])
    StepActor(policy["config"]).load_state_dict(policy["ema"], strict=True)
    torch.save(policy, dest)


if __name__ == "__main__":
    root = Path("results/btp")
    export(
        root / "m6_hard/run/weights_16000.pt",
        root / "m8/initial.pt",
        root / "m8/distilled_eval.pt",
    )
