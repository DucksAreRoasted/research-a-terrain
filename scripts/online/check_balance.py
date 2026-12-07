"""Development-only G1 posture ablation. Never load this probe in training."""

import argparse
import json
from pathlib import Path

import torch

from scripts.online.evaluate_flat import evaluate, flat_gate


class BalanceProbe:
    def __init__(self, actor, params, scale):
        self.actor = actor
        self.scale = scale
        self.x = params
        self.sign = params.new_tensor([1, -1, -1, 1, 1, -1])

    def mean(self, history, mask, command):
        x = self.x
        h = history[:, -1]
        z = self.actor.mean(history, mask, command) * self.scale
        # Sagittal offsets shared across legs, lateral offsets reflected.
        z[:, :6] += x[:6]
        z[:, 6:12] += self.sign * x[:6]
        z[:, 14] += x[6]
        # Current gravity projection, local velocity, pitch rate and joint offsets.
        z[:, [4, 10]] += (h[:, [0, 3, 7]] * x[7:10]).sum(1, keepdim=True)
        z[:, [5, 11]] += (h[:, [1, 4]] * x[10:12]).sum(1, keepdim=True)
        z[:, [4, 10]] += (
            h[:, [9, 15]].mean(1) * x[12] + h[:, [12, 18]].mean(1) * x[13]
        )[:, None]
        return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("parameters", type=Path)
    parser.add_argument("--seed", type=int, default=2741)
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    x = torch.tensor(
        json.loads(args.parameters.read_text()), device="cuda", dtype=torch.float32
    )
    if x.shape != (14,) or not x.isfinite().all() or not 1 <= args.steps <= 1000:
        parser.error("Expected 14 finite coefficients and 1–1000 control steps")
    bias = x.clone()
    bias[7:] = 0
    probes = {
        "scaled": lambda actor: BalanceProbe(actor, torch.zeros_like(x), 0.12),
        "posture": lambda actor: BalanceProbe(actor, bias, 0.12),
        "feedback": lambda actor: BalanceProbe(actor, x, 0.12),
        "feedback_only": lambda actor: BalanceProbe(actor, x, 0.0),
    }
    rows = list(evaluate(state, probes=probes, seed=args.seed, steps_limit=args.steps))
    for row in rows:
        print(json.dumps(dict(row, seed=args.seed, steps=args.steps), allow_nan=False))
    print(json.dumps({"ema_gate": flat_gate(rows)}))


if __name__ == "__main__":
    main()
