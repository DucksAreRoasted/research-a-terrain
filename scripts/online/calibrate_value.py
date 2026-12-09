"""Repair the critic from a fixed replay snapshot, keeping every actor weight fixed."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from research_a.online.actions import JointTargets
from research_a.online.collector import ColdActor
from research_a.online.env import flat_model
from research_a.online.policy import Policy, check_value, physical_targets
from research_a.online.replay import OnlineReplay


def calibrate(snapshot, seed):
    replay = OnlineReplay(
        snapshot["config"]["envs"], "cuda", snapshot["config"]["capacity"]
    )
    replay.count = snapshot["count"]
    replay.generation.copy_(snapshot["generation"])
    replay.data = {k: v.cuda() for k, v in snapshot["replay"].items()}
    config = snapshot["config"]
    p = Policy(
        ColdActor(config=config).cuda(),
        JointTargets(flat_model(), "cuda", tgi_pose=config.get("tgi_pose", False)),
    )
    p.load_state_dict(snapshot["policy"])
    rng = torch.Generator(device="cuda").manual_seed(seed)
    before = check_value(p.critic, replay, seed + 1, monitor=True)
    samples = []
    for _ in range(16):
        b = replay.sample(2048, generator=rng, starts_only=True)
        samples.append(physical_targets(replay, b, calibration=True))
    x, y = [torch.cat(rows) for rows in zip(*samples, strict=True)]
    if len(y) < 1024:
        raise RuntimeError(
            "Insufficient completed physical outcomes for critic fitting"
        )
    # Fit only the critic. Restore the joint learning rate before exporting.
    old = [opt.param_groups[0]["lr"] for opt in p.critic_opts]
    for opt in p.critic_opts:
        opt.param_groups[0]["lr"] = 0.002
    count = 0
    for _ in range(20):
        for idx in torch.randperm(len(y), device=x.device, generator=rng).split(1024):
            p.critic.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(p.critic(x[idx]).flatten(), y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                p.critic.parameters(), 1.0, error_if_nonfinite=True
            )
            for opt in p.critic_opts:
                opt.step()
            count += 1
    for opt, lr in zip(p.critic_opts, old, strict=True):
        opt.param_groups[0]["lr"] = lr
    after = check_value(p.critic, replay, seed + 1, monitor=True)
    report = {
        "seed": seed,
        "examples": len(y),
        "steps": count,
        "before": before,
        "after": after,
    }
    print(json.dumps(report, allow_nan=False), flush=True)
    if not after["bootstrap"] or after["value_mae"] >= before["value_mae"]:
        raise RuntimeError(
            "Held-out physical values did not meet the recovery criteria"
        )
    p.bootstrap = after["bootstrap"]
    snapshot["policy"] = p.state_dict()
    snapshot["critic_calibration_steps"] = (
        snapshot.get("critic_calibration_steps", 0) + count
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=3117)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new checkpoint path")
    checkpoint = torch.load(
        args.source, map_location="cpu", mmap=True, weights_only=True
    )
    calibrate(checkpoint, args.seed)
    tmp = args.output.with_suffix(".partial")
    torch.save(checkpoint, tmp)
    tmp.replace(args.output)
