"""Independent foot-force and impact checks on fresh flat physics and landing episodes."""

import argparse
import json
from pathlib import Path

import torch

from research_a.online.collector import ColdActor, Collector
from research_a.online.dynamics import FlatGeometry, new_model, predict
from research_a.online.env import FlatG1
from research_a.online.tgi_flat import FlatReward


def metrics(pred, truth):
    error = (pred - truth).norm(dim=-1)
    actual = truth.norm(dim=-1) > 450
    detected = pred.norm(dim=-1) > 450
    hits = (actual & detected).sum().item()
    positives = actual.sum().item()
    count = detected.sum().item()
    return {
        "foot_steps": actual.numel(),
        "mean_vector_error_n": error.mean().item(),
        "vertical_mae_n": (pred - truth)[..., 2].abs().mean().item(),
        "impact_labels": positives,
        "impact_predictions": count,
        "hits": hits,
        "precision": hits / count if count else None,
        "recall": hits / positives if positives else None,
        "f1": 2 * hits / (positives + count) if positives + count else None,
    }


@torch.no_grad()
def evaluate(snapshot, seed=71341):
    config = snapshot["config"]
    if not config.get("force_head"):
        raise ValueError("This checkpoint has no force head")
    torch.manual_seed(seed)
    n = 512
    env = FlatG1(n, foot_sensors=True, config=config)
    geo = FlatGeometry(env.model, env.device)
    model = new_model(env.device, config).eval()
    model.load_state_dict(snapshot["model"])
    actor = ColdActor(config=config).cuda().eval()
    actor.load_state_dict(snapshot["actor"])
    for landing in (False, True):
        env.reset()
        collector = Collector(env, actor, seed=seed, capacity=200)
        collector.flat_reward = FlatReward(geo, env.joints)
        if landing:
            # A separate stress set, never used for optimization or reported as walking.
            env.qpos[:, 2] += torch.linspace(0.005, 0.06, n, device=env.device)
            env.qvel[:, 2] = -torch.linspace(0, 0.75, n, device=env.device)
        steps = 16 if landing else 200
        collector.collect(steps, update_norm=False)
        pool = collector.replay
        data = pool.data
        pred, truth = [], []
        for t in range(0, steps, 8):
            valid = data["episode"][t] == data["episode"][t + 7]
            ids = valid.nonzero().flatten()
            if not len(ids):
                continue
            forces = []
            predict(
                model,
                geo,
                data["state"][t, ids],
                data["target"][t : t + 8, ids].transpose(0, 1),
                data["previous"][t, ids],
                forces=forces,
            )
            pred.append(torch.stack(forces))
            truth.append(data["foot_force"][t : t + 8, ids])
        p, y = torch.cat(pred, 1), torch.cat(truth, 1)
        # Teacher-forced one-step prediction across every transition, including resets' terminal frames.
        single = []
        for t in range(0, steps, 8):
            force = []
            predict(
                model,
                geo,
                data["state"][t : t + 8].flatten(0, 1),
                data["target"][t : t + 8].flatten(0, 1)[:, None],
                data["previous"][t : t + 8].flatten(0, 1),
                forces=force,
            )
            single.append(force[0])
        yield {
            "iteration": snapshot["iteration"],
            "seed": seed,
            "case": "landing" if landing else "policy",
            "one_step": metrics(
                torch.cat(single), data["foot_force"][:steps].flatten(0, 1)
            ),
            "eight_step_rollout": metrics(p, y),
            "last_step": metrics(p[-1], y[-1]),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=71341)
    args = parser.parse_args()
    checkpoint = torch.load(
        args.checkpoint, weights_only=True, map_location="cpu", mmap=True
    )
    for row in evaluate(checkpoint, args.seed):
        print(json.dumps(row, allow_nan=False), flush=True)
