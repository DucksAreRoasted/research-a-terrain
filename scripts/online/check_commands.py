"""Measure eight-step command response in closed-loop physics and imagination."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from research_a.models.rollout import heading, mv, unpack
from research_a.online.collector import ColdActor, proprioception
from research_a.online.dynamics import FlatGeometry, dynamics_step, new_model
from research_a.online.env import FlatG1
from research_a.online.policy import frame
from research_a.online.replay import FRAME, HISTORY, HORIZON


def forward_speed(state):
    return mv(heading(state[1]).mT, state[3])[:, 0]


@torch.no_grad()
def run(env, actor, model, geo, prefix, prefix_speed, seed):
    env.reset()
    n = env.num_envs // 2
    generator = torch.Generator(device=env.device).manual_seed(seed)
    command = env.qpos.new_zeros(2 * n, 3)
    command[:, 0] = prefix_speed
    history = env.qpos.new_zeros(2 * n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=env.device)

    def noise():
        return torch.randn((n, 29), generator=generator, device=env.device).repeat(2, 1)

    def observe():
        history[:, :-1] = history[:, 1:].clone()
        previous = env.joints.from_controls(env.ctrl)
        history[:, -1] = proprioception(env.state(), env.joints.default, previous)

    for _ in range(prefix):
        observe()
        action = actor(history, env.steps[:, None] >= lag, command, noise())
        _, _, fall, _ = env.step(action)
        if fall.any():
            raise RuntimeError("Fall before command switch")

    # Start both commands at the identical state, including solver warm-start.
    for tensor in (
        env.qpos,
        env.qvel,
        env.ctrl,
        wp.to_torch(env.sim.wp_data.qacc_warmstart),
        history,
    ):
        tensor[n:] = tensor[:n]
    command[:n, 0] = 0
    command[n:, 0] = 0.2
    observe()
    imagined = history.clone()
    state = unpack(env.state())
    previous = env.joints.from_controls(env.ctrl)
    speeds = []
    for step in range(HORIZON):
        if step:
            observe()
        mask = env.steps[:, None] >= lag
        eps = noise()
        action = actor(history, mask, command, eps)
        target = env.joints.targets(actor(imagined, mask, command, eps))
        physical, _, fall, _ = env.step(action)
        if fall.any():
            raise RuntimeError("Fall inside the paired command window")
        state, _, _ = dynamics_step(model, geo, state, target, previous)
        previous = target
        imagined = torch.cat(
            (imagined[:, 1:], frame(state, env.joints.default, target)[:, None]), 1
        )
        speeds.append(
            torch.stack((forward_speed(unpack(physical)), forward_speed(state)))
        )
    stop, go = torch.stack(speeds).mean(0).chunk(2, dim=1)
    actual, predicted = go - stop
    return {
        "prefix": prefix,
        "prefix_speed": prefix_speed,
        "seed": seed,
        "pairs": n,
        "horizon": HORIZON,
        "physics_delta_vx": actual.mean().item(),
        "model_delta_vx": predicted.mean().item(),
        "delta_mae": (actual - predicted).abs().mean().item(),
        "positive_physics_fraction": (actual > 0).float().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.checkpoint:
        snapshot = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        config = snapshot["config"]
        env = FlatG1(256, config=config)
        geo = FlatGeometry(env.model, env.device)
        actor = ColdActor(config=config).to(env.device).eval()
        model = new_model(env.device, config).eval()
        actor.load_state_dict(snapshot["actor"])
        model.load_state_dict(snapshot["model"])
        for speed in (0.0, 0.2):
            for prefix in (5, 20, 40):
                row = run(env, actor, model, geo, prefix, speed, 6103 + prefix)
                row.update(run=path.parent.name, iteration=snapshot["iteration"])
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
