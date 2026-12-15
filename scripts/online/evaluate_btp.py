"""Run the same six-family physical validation as a fresh FPM+BTP run."""

import argparse
import json

import torch

from research_a.online.btp import BodyTrajectory
from research_a.online.low_step import StepActor


def load_policy(snapshot, device):
    config = snapshot["config"]
    if not config.get("btp") or config.get("scan_source") != "pstm":
        raise ValueError("Expected a BTP checkpoint with causal PSTM")
    actor = StepActor(config).to(device).eval()
    actor.load_state_dict(snapshot["ema"])
    body = BodyTrajectory().to(device).eval()
    body.load_state_dict(snapshot["btp"])
    return actor, body


def main():
    from train_terrain_wm import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    args = parser.parse_args()
    cp = torch.load(args.weights, map_location="cpu", weights_only=True)
    actor, body = load_policy(cp, "cuda")
    run = cp["run"]
    outcomes = evaluate(
        actor,
        cp["config"],
        run["eval_rows"],
        run["episode_steps"],
        run["eval_seed"],
        repeats=run["eval_repeats"],
        actor_observation="pstm",
        pstm_backend="gpu",
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        fpm_active=cp["fpm_active"],
        btp=body,
    )
    print(json.dumps({"round": cp["round"], "outcomes": outcomes}, allow_nan=False))


if __name__ == "__main__":
    main()
