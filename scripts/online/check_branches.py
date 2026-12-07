"""Development gate for short, paired action perturbations on the flat G1."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from research_a.models.rollout import advance, unpack
from research_a.online.collector import ColdActor, proprioception
from research_a.online.dynamics import FlatGeometry, new_model
from research_a.online.env import FlatG1
from research_a.online.policy import balance_cost, reward
from research_a.online.replay import FRAME, HISTORY

# A pass only opens development at that horizon, under this perturbation scale.
MIN_AGREEMENT = 0.60
STARTS = 128
DIRECTIONS = 4
BRANCHES = 1 + 2 * DIRECTIONS


def run(model, actor, env, geo, prefix, speed, scale, horizons):
    env.reset()
    n = env.num_envs
    command = env.qpos.new_zeros(n, 3)
    command[:, 0] = speed
    hist = env.qpos.new_zeros(n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=env.device)
    initial = env.state()
    previous = env.joints.from_controls(env.ctrl)

    def nominal():
        hist[:, :-1] = hist[:, 1:].clone()
        hist[:, -1] = proprioception(initial, env.joints.default, previous)
        noise = torch.randn(STARTS, 29, device=env.device)
        u = actor(
            hist[::BRANCHES],
            env.steps[::BRANCHES, None] >= lag,
            command[::BRANCHES],
            noise,
        )
        return u.repeat_interleave(BRANCHES, 0)

    for _ in range(prefix):
        initial, previous, fall, _ = env.step(nominal())
        if fall.any():
            raise RuntimeError("Premature fall in the common prefix")
    # Copy the nominal solver state too. Parallel contacts can diverge in the prefix.
    for v in (env.qpos, env.qvel, wp.to_torch(env.sim.wp_data.qacc_warmstart)):
        v.copy_(v[::BRANCHES].repeat_interleave(BRANCHES, 0))
    initial = env.state()
    state = unpack(initial)
    truth = initial.new_zeros(n)
    forecast = initial.new_zeros(n)
    previous_model = previous
    actions = []
    results = []
    live = torch.ones_like(env.steps, dtype=torch.bool)
    predicted_live = live.clone()
    for t in range(max(horizons)):
        base = nominal()
        direction = torch.randn(STARTS, DIRECTIONS, 29, device=env.device) * scale
        offsets = torch.cat(
            [torch.zeros_like(direction[:, :1]), direction, -direction], 1
        )
        initial, previous, fall, _ = env.step(base + offsets.flatten(0, 1))
        truth += live * (reward(unpack(initial), command) - 2 * fall.float())
        live = live & ~fall
        target = previous.detach().requires_grad_()
        actions.append(target)
        features = geo.features(state, target, previous_model)
        state = advance(state, model(features)[:, :70])
        previous_model = target
        failed = (state[0][:, 2] < 0.5) | (state[1][:, 2, 2] < 0.65)
        forecast = forecast + predicted_live * (
            reward(state, command) - 2 * failed.float()
        )
        predicted_live = predicted_live & ~failed
        if t + 1 not in horizons:
            continue

        def diff(x):
            x = x.unflatten(0, (STARTS, BRANCHES))
            return x[:, 1 : 1 + DIRECTIONS] - x[:, 1 + DIRECTIONS :]

        def directional_derivative(score):
            grads = torch.autograd.grad(
                score[::BRANCHES].sum(), actions, retain_graph=True
            )
            return sum(
                (g[::BRANCHES, None] * diff(a)).sum(-1)
                for g, a in zip(grads, actions, strict=True)
            )

        linear = directional_derivative(forecast)
        real = diff(truth)
        predicted = diff(forecast)
        physical_cost = diff(balance_cost(unpack(initial), command, geo))
        model_cost = balance_cost(state, command, geo)
        cost_gradient = directional_derivative(model_cost)
        scores = (
            linear,
            real,
            predicted,
            physical_cost,
            diff(model_cost),
            cost_gradient,
        )
        if not torch.isfinite(torch.stack(scores)).all():
            raise FloatingPointError("Nonfinite branch outcome")

        def agreement(x, reference):
            return (0.5 + 0.5 * (x * reference).sign().mean()).item()

        results.append(
            {
                "prefix": prefix,
                "falls": (~live).sum().item(),
                "predicted_falls": (~predicted_live).sum().item(),
                "pelvis_m": (state[0] - initial[:, :3]).norm(dim=-1).mean().item(),
                "velocity_m_s": (state[3] - initial[:, 36:39])
                .norm(dim=-1)
                .mean()
                .item(),
                "speed": speed,
                "horizon": t + 1,
                "scale": scale,
                "ranking": agreement(predicted, real),
                "gradient": agreement(linear, real),
                "balance_ranking": agreement(diff(model_cost), physical_cost),
                "balance_gradient": agreement(cost_gradient, physical_cost),
                "actual_spread": real.abs().mean().item(),
                "predicted_spread": predicted.abs().mean().item(),
            }
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=1903)
    p.add_argument("--scale", type=float, default=0.05)
    p.add_argument("--horizon", type=int, choices=(8, 16, 32), default=8)
    args = p.parse_args()
    horizons = [h for h in (1, 4, 8, 16, 32) if h <= args.horizon]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    torch.manual_seed(args.seed)
    env = FlatG1(STARTS * BRANCHES)
    model = new_model(env.device).requires_grad_(False)
    actor = ColdActor().to(env.device).requires_grad_(False)
    model.load_state_dict(checkpoint["model"])
    actor.load_state_dict(checkpoint["actor"])
    geo = FlatGeometry(env.model, env.device)
    rows = []
    for speed in (0.0, 0.2):
        for prefix in (5, 20, 40):
            rows.extend(
                run(model, actor, env, geo, prefix, speed, args.scale, horizons)
            )
    for row in rows:
        print(json.dumps(row))
    for h in horizons:
        subset = [r for r in rows if r["horizon"] == h]
        print(
            json.dumps(
                {
                    "horizon": h,
                    "seed": args.seed,
                    "starts": STARTS * len(subset),
                    "directions": DIRECTIONS,
                    "updates": checkpoint["updates"],
                    "minimum": MIN_AGREEMENT,
                    "passed": all(
                        min(r["ranking"], r["gradient"]) >= MIN_AGREEMENT
                        for r in subset
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
