"""Fit a causal riser readout on fixed imagined trajectories and physics labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research_a.models.rollout import unpack
from research_a.online.env import flat_model
from research_a.online.low_step import LowStep, RiserStepDynamics, StepGeometry
from scripts.online.fit_low_step import TRAIN_SEEDS, dataset


@torch.no_grad()
def feature_bank(model, geo, data):
    device = model.x_mean.device
    roots, branches, steps, _ = data["target"].shape
    raw = data["state"][:, :, 0].reshape(-1, 71)
    target = data["target"].reshape(-1, steps, 29)
    previous = np.repeat(data["previous"], branches, axis=0)
    inputs, logits = [], []
    for start in range(0, len(raw), 384):
        rows = slice(start, start + 384)
        state = unpack(torch.as_tensor(raw[rows], device=device))
        prev = torch.as_tensor(previous[rows], device=device)
        u = torch.as_tensor(target[rows], device=device)
        obs, events = [], []
        for current in u.unbind(1):
            (state, _, _, _, event), obs_t = model.transition_features(
                state, geo, current, prev
            )
            obs.append(obs_t)
            events.append(event)
            prev = current
        inputs.append(torch.stack(obs, 1))
        logits.append(torch.stack(events, 1))
    shape = roots * branches, steps, 2, 2
    return torch.cat(inputs), torch.cat(logits).reshape(shape)


def train(model, observations, logits, data, rounds):
    device = model.x_mean.device
    roots, branches, steps, _, _ = data["events"].shape
    swing = torch.as_tensor(data["phases"][:, 2].astype(np.int64), device=device)
    swing = swing.repeat_interleave(branches)
    rows = torch.arange(roots * branches, device=device)
    tick = torch.arange(steps, device=device)
    events = torch.as_tensor(
        data["events"].reshape(-1, steps, 2, 2), device=device
    ).permute(0, 3, 1, 2)[rows, swing]
    physical_front = events[..., 0] >= 25
    physical_top = events[..., 1] >= 35
    predicted_top = logits.permute(0, 3, 1, 2)[rows, swing, :, 1].sigmoid() >= 0.5

    def until_support(support):
        end = torch.where(support.sum(1) >= 2, support.long().argmax(1), steps - 1)
        return tick <= end[:, None]

    risk = (physical_front & until_support(physical_top)).any(1)
    prefix = until_support(predicted_top)
    positive = risk.nonzero().flatten()
    negative = (~risk).nonzero().flatten()
    optim = torch.optim.AdamW(model.riser_readout.parameters(), lr=8e-4)
    rng = torch.Generator(device=device).manual_seed(4511)
    for it in range(rounds):
        pick = torch.cat(
            (
                positive[
                    torch.randint(len(positive), (64,), device=device, generator=rng)
                ],
                negative[
                    torch.randint(len(negative), (64,), device=device, generator=rng)
                ],
            )
        )
        pred = model.riser_logits(observations[pick], logits[pick])
        pred = pred.gather(2, swing[pick, None, None].expand(-1, steps, 1)).squeeze(2)
        maximum_before_load = pred.masked_fill(~prefix[pick], -1e4).amax(1)
        branch_loss = F.binary_cross_entropy_with_logits(
            maximum_before_load, risk[pick].float()
        )
        # Frame labels anchor timing; the max loss keeps a transient impact
        # visible when judging the whole approach up to first support.
        frame_loss = F.binary_cross_entropy_with_logits(
            pred, physical_front[pick].float(), pos_weight=pred.new_tensor(3.0)
        )
        loss = branch_loss + 0.5 * frame_loss
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if (it + 1) % 200 == 0 or it + 1 == rounds:
            print(
                json.dumps({"readout_updates": it + 1, "loss": float(loss.detach())}),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=1000)
    args = parser.parse_args()
    torch.manual_seed(2719)
    model = RiserStepDynamics().cuda()
    weights = torch.load(args.model, map_location="cpu", mmap=True, weights_only=True)
    restored = model.load_state_dict(weights, strict=False)
    if restored.unexpected_keys or any(
        not k.startswith("riser_readout.") for k in restored.missing_keys
    ):
        raise ValueError("Expected a landing-aware low-step checkpoint")
    terrain = LowStep()
    geo = StepGeometry(flat_model(terrain=terrain), "cuda", terrain)
    data = dataset(args.data, TRAIN_SEEDS)
    features, logits = feature_bank(model.eval(), geo, data)
    train(model, features, logits, data, args.updates)
    torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    main()
