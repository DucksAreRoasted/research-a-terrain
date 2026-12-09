"""Train a five-frame stair policy with a frozen world model."""

import argparse
import copy
import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research_a.models.rollout import heading, unpack
from research_a.online.collector import proprioception
from research_a.online.low_step import RiserStepDynamics, StepActor
from research_a.online.policy import Mirror, flat_returns, frame, frozen
from research_a.online.replay import FRAME, HISTORY, OnlineReplay
from research_a.online.staircase import Staircase, StaircaseG1, StairGeometry, steering
from research_a.perception.observations import PELVIS_GRID
from research_a.robots.g1 import CONTROL_DECIMATION, SIM_DT

EVAL_SEEDS = (181, 2741)
COURSE_STEERING = {"lateral_gain": 0.6, "yaw_gain": 0.35, "lateral_limit": 0.08}


@torch.no_grad()
def project_terrain_mirror(layer, mirror):
    """Project the linear residual onto the left-right equivariant subspace."""
    grid_shape = (2, *PELVIS_GRID.shape[:2])
    reflected_input = layer.weight.unflatten(1, grid_shape).flip(-1).flatten(1)
    layer.weight.lerp_(mirror.action(reflected_input.T).T, 0.5)
    layer.bias.lerp_(mirror.action(layer.bias), 0.5)


def mirrored_starts(count, pending, generator, terrain):
    """Consume paired reset poses, carrying one mirror across odd reset batches."""
    pairs = (count - len(pending) + 1) // 2
    u = torch.rand(pairs, 4, device=pending.device, generator=generator)
    x = torch.where(u[:, 0] < 0.55, -0.6, u[:, 1] * (terrain.finish + 0.40) - 0.4)
    y = (2 * u[:, 2] - 1) * 0.12
    yaw = (2 * u[:, 3] - 1) * math.radians(12)
    pair = torch.stack((torch.stack((x, y, yaw), 1), torch.stack((x, -y, -yaw), 1)), 1)
    starts = torch.cat((pending, pair.flatten(0, 1)))
    return starts[:count], starts[count:]


def observation(geo, state):
    z, valid = geo.observations(state).chunk(2, 1)
    return torch.cat(((z - z.mean(1, keepdim=True)) * 10, valid - 1), 1)


def task_reward(geo, before, after, command, force, riser, target, previous):
    p, r, _, v, w, _ = after
    track = 2 * torch.exp(-((v[:, :2] - command[:, :2]).square().sum(1) / 0.25))
    align = 3 * (1 - heading(r)[:, 0, 0])
    turn = 0.10 * (w[:, 2] - command[:, 2]).square()
    offset = p[:, 1].abs() / geo.terrain.half_width
    center = 1.5 * offset.square()
    lane = ((1 - offset) / 0.2).clamp(0, 1)
    upright = 0.35 * (r[:, 2, 2] - 0.8)
    progress = 10 * (p[:, 0] - before[0][:, 0]).clamp(-0.05, 0.05)
    balance = 0.12 * w[:, :2].square().sum(1) + 0.7 * r[:, 2, 1].square()
    impact = 0.5 * (force.norm(dim=-1) - 450).relu().sum(1) / 100
    risk = riser.sum(1)
    smooth = 0.25 * (target - previous).square().sum(1)
    valid = torch.sigmoid((p[:, 2] - geo.terrain.height(p[:, :2]) - 0.43) * 55)
    valid = valid * torch.sigmoid((r[:, 2, 2] - 0.65) * 40)
    reward = lane * (track + upright + progress)
    reward -= align + turn + center + balance + impact + risk + smooth
    return 0.02 * reward, valid * lane


def contact_poses(poses, ticks):
    w, x, y, z = poses[:, 3:7].unbind(1)
    yaw = torch.rad2deg(
        torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    )
    return [
        {"time_s": tick * SIM_DT, "x_m": xy[0], "y_m": xy[1], "yaw_deg": angle}
        if tick >= 0
        else None
        for tick, xy, angle in zip(
            ticks.tolist(), poses[:, :2].tolist(), yaw.tolist(), strict=True
        )
    ]


class Pilot:
    def __init__(self, actor, model, env, geo, seed, *, steer=None):
        self.actor, self.env, self.geo = actor, env, geo
        self.model = model.eval().requires_grad_(False)
        self.steer = steer
        self.mirror = Mirror(env.joints) if steer is not None else None
        self.pending_start = env.qpos.new_empty((0, 3))
        if self.mirror is not None:
            project_terrain_mirror(actor.terrain_residual, self.mirror)
        self.ema = copy.deepcopy(actor).requires_grad_(False)
        self.rng = torch.Generator(device=env.device).manual_seed(seed)
        n = env.num_envs
        self.command = env.qpos.new_tensor([[0.45, 0, 0]]).expand(n, -1)
        self.lag = torch.arange(HISTORY - 1, -1, -1, device=env.device)
        self.history = env.qpos.new_zeros(n, HISTORY, FRAME)
        self.replay = OnlineReplay(n, env.device, 200)
        self.critic = nn.Sequential(
            nn.Linear(558, 256), nn.ELU(), nn.Linear(256, 1)
        ).cuda()
        self.actor_opt = torch.optim.Adam(actor.terrain_residual.parameters(), lr=8e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.attempts = self.exits = self.falls = 0

    @torch.no_grad()
    def reset_training(self, ids):
        e = self.env
        e.reset(ids)
        self.history[ids] = 0
        if self.steer is None:
            u = torch.rand(len(ids), 2, device=e.device, generator=self.rng)
            e.qpos[ids, 0] = torch.where(
                u[:, 0] < 0.55, -0.6, u[:, 1] * (e.terrain.finish + 0.40) - 0.4
            )
        else:
            starts, self.pending_start = mirrored_starts(
                len(ids), self.pending_start, self.rng, e.terrain
            )
            e.qpos[ids, :2] = starts[:, :2]
            half_yaw = starts[:, 2] / 2
            c, s = half_yaw.cos(), half_yaw.sin()
            w, x, y, z = e.qpos[ids, 3:7].unbind(1)
            e.qpos[ids, 3:7] = torch.stack(
                (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), 1
            )
        e.qpos[ids, 2] += e.terrain.height(e.qpos[ids, :2])

    @torch.no_grad()
    def collect(self, steps):
        e = self.env
        for _ in range(steps):
            raw = e.state()
            state = unpack(raw)
            prev = e.joints.from_controls(e.ctrl)
            feat = proprioception(raw, e.joints.default, prev)
            self.history = torch.cat((self.history[:, 1:], feat[:, None]), 1)
            mask = e.steps[:, None] >= self.lag
            terrain = observation(self.geo, state)
            command = (
                self.command if self.steer is None else self.steer(state, self.command)
            )
            mean = self.actor.mean(self.history, mask, command, terrain)
            noise = torch.randn(mean.shape, device=e.device, generator=self.rng)
            act = self.actor.transform(mean + 0.13 * noise).clamp(-10, 10)
            nxt, _, fallen, timeout, _, _ = e.step(act)
            failed = fallen | e.lateral_exit
            self.replay.append(
                state=raw,
                next_state=nxt,
                episode=e.episode,
                step=e.steps - 1,
                fallen=failed,
                timeout=timeout,
                frame=feat,
                previous=prev,
            )
            done = failed | timeout
            self.attempts += done.sum().item()
            self.falls += fallen.sum().item()
            self.exits += e.lateral_exit.sum().item()
            ids = done.nonzero().flatten()
            if len(ids):
                self.reset_training(ids)

    def update_actor(self, count, horizon):
        b = self.replay.sample(count, generator=self.rng, starts_only=True)
        state = unpack(b["state"][:, 0])
        hist, mask = b["history"], b["history_mask"]
        prev = b["previous"][:, 0]
        nominal = self.command[b["env"]]

        def value_input(terrain, command):
            return torch.cat((self.actor.norm(hist, mask, command), terrain), 1)

        rewards, survival, choices = [], [], []
        self.actor_opt.zero_grad(set_to_none=True)
        with frozen(self.critic):
            for _ in range(horizon):
                terrain = observation(self.geo, state)
                command = nominal if self.steer is None else self.steer(state, nominal)
                choices.append(value_input(terrain, command))
                a = self.actor.mean(hist, mask, command, terrain)
                noise = torch.randn(a.shape, device=a.device, generator=self.rng)
                target = self.env.joints.targets(self.actor.transform(a + 0.12 * noise))
                following, _, _, force, events = self.model.transition(
                    state, self.geo, target, prev
                )
                # Corridor rewards use the world-axis goal, not the body-frame correction.
                reward, valid = task_reward(
                    self.geo,
                    state,
                    following,
                    nominal,
                    force,
                    events[:, 0].sigmoid(),
                    target,
                    prev,
                )
                rewards.append(reward)
                survival.append(valid)
                hist = torch.cat(
                    (
                        hist[:, 1:],
                        frame(following, self.env.joints.default, target)[:, None],
                    ),
                    1,
                )
                mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
                state, prev = following, target
            command = nominal if self.steer is None else self.steer(state, nominal)
            choices.append(value_input(observation(self.geo, state), command))
            inp = torch.stack(choices)
            values = self.critic(inp).squeeze(-1)
            score, label = flat_returns(rewards, survival, values)
            loss = (
                -score.mean()
                + 0.01 * self.actor.terrain_residual.weight.square().mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid stair imagination score")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor.terrain_residual.parameters(), 0.5, error_if_nonfinite=True
        )
        self.actor_opt.step()
        if self.mirror is not None:
            project_terrain_mirror(self.actor.terrain_residual, self.mirror)
        with torch.no_grad():
            for avg, p in zip(
                self.ema.parameters(), self.actor.parameters(), strict=True
            ):
                avg.lerp_(p, 0.04)
        x = inp[:-1].detach().flatten(0, 1)
        y = label.reshape(-1)
        for _ in range(3):
            self.critic_opt.zero_grad(set_to_none=True)
            loss_v = F.mse_loss(self.critic(x).squeeze(-1), y)
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), 1.0, error_if_nonfinite=True
            )
            self.critic_opt.step()
        return score.detach().mean()


@torch.no_grad()
def evaluate(actor, config, terrain, seed, *, command_fn=None, trace=None):
    n = 24
    e = StaircaseG1(n, terrain, config, track_treads=True)
    g = StairGeometry(e.model, e.device, terrain)
    rng = torch.Generator(device=e.device).manual_seed(seed)
    e.qvel[:, :2] = 0.01 * torch.randn((n, 2), device=e.device, generator=rng)
    prev = e.joints.from_controls(e.ctrl)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    h = e.qpos.new_zeros(n, HISTORY, FRAME)
    cmd = e.qpos.new_tensor([[0.45, 0, 0]]).expand(n, -1)
    active = torch.ones(n, dtype=torch.bool, device=e.device)
    hits = torch.zeros_like(active)
    best = e.qpos[:, 0].clone()
    falls = torch.zeros_like(active)
    exits = torch.zeros_like(active)
    success = torch.zeros_like(active)
    loaded = torch.zeros_like(e.tread_progress.touched)
    ordered = torch.zeros_like(e.tread_progress.ordered)
    last_tick = torch.zeros_like(e.steps)
    final = e.qpos[:, :2].clone()
    if trace is not None:
        trace.append((e.qpos.clone(), ordered, active.clone(), cmd))
    for _ in range(e.max_steps):
        raw = e.state()
        state = unpack(raw)
        h = torch.cat(
            (h[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        current_cmd = cmd if command_fn is None else command_fn(state, cmd)
        a = actor.mean(h, e.steps[:, None] >= lag, current_cmd, observation(g, state))
        next_raw, prev, fallen, done, _, events = e.step(actor.transform(a))
        hits |= active & events[:, 0].any(1)
        best = torch.where(active, torch.maximum(best, next_raw[:, 0]), best)
        falls |= active & fallen
        exits |= active & e.lateral_exit
        loaded |= active[:, None] & e.tread_progress.touched
        ordered = torch.where(active, e.tread_progress.ordered, ordered)
        last_tick = torch.where(active, e.steps * CONTROL_DECIMATION, last_tick)
        final = torch.where(active[:, None], next_raw[:, :2], final)
        success |= (
            active
            & done
            & (next_raw[:, 0] >= terrain.finish + 0.15)
            & (ordered == terrain.count)
        )
        if trace is not None:
            trace.append((next_raw[:, :36], ordered, active.clone(), current_cmd))
        active &= ~(done | fallen | e.lateral_exit)
        if not active.any():
            break
    progress = e.tread_progress
    contact = contact_poses(
        progress.before_contact,
        progress.first_contact_tick.masked_fill(
            progress.first_contact_tick >= last_tick, -1
        ),
    )
    support = contact_poses(
        progress.at_support,
        progress.first_support_tick.masked_fill(
            progress.first_support_tick > last_tick, -1
        ),
    )
    straight = sum(
        pose is not None and abs(pose["y_m"]) <= 0.1 and abs(pose["yaw_deg"]) <= 10
        for pose in support
    )
    pose_summary = {"straight_on_tread_1": straight}
    for name, samples in (("before_contact", contact), ("tread_1", support)):
        valid_poses = [pose for pose in samples if pose is not None]
        pose_summary[f"{name}_count"] = len(valid_poses)
        for key in ("y_m", "yaw_deg"):
            pose_summary[f"median_abs_{name}_{key}"] = (
                float(np.median([abs(pose[key]) for pose in valid_poses]))
                if valid_poses
                else None
            )
    return {
        "seed": seed,
        "episodes": n,
        "success": success.sum().item(),
        "falls": falls.sum().item(),
        "lateral_exits": exits.sum().item(),
        "x_finish_in_lane": ((final[:, 0] >= terrain.finish + 0.15) & ~exits & ~falls)
        .sum()
        .item(),
        "loaded_per_tread": loaded.sum(0).tolist(),
        "reached_in_order": [
            (ordered >= level).sum().item() for level in range(1, terrain.count + 1)
        ],
        "max_ordered_tread_histogram": torch.bincount(
            ordered, minlength=terrain.count + 1
        ).tolist(),
        "riser_hit": hits.sum().item(),
        "mean_farthest_x_m": best.mean().item(),
        "max_farthest_x_m": best.max().item(),
        **pose_summary,
        "per_episode": [
            {
                "episode": i,
                "success": ok,
                "fall": fall,
                "lateral_exit": exit_,
                "highest_ordered_tread": level,
                "loaded_treads": [j for j, flag in enumerate(treads, 1) if flag],
                "end_xy_m": xy,
                "before_contact": contact[i],
                "tread_1": support[i],
            }
            for i, (ok, fall, exit_, level, treads, xy) in enumerate(
                zip(
                    success.tolist(),
                    falls.tolist(),
                    exits.tolist(),
                    ordered.tolist(),
                    loaded.tolist(),
                    final.tolist(),
                    strict=True,
                )
            )
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="E6 checkpoint or stair pilot")
    parser.add_argument("step_model", type=Path, nargs="?", help="Required with E6")
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument(
        "--closed-loop",
        action="store_true",
        help="Train closed-loop steering with mirrored starts and residual",
    )
    args = parser.parse_args()
    torch.manual_seed(213)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    config = checkpoint["config"]
    stair = Staircase()
    env = StaircaseG1(args.envs, stair, config)
    geo = StairGeometry(env.model, env.device, stair)
    actor = StepActor(config).cuda()
    if "ema" in checkpoint:
        actor.load_state_dict(checkpoint["ema"])
    else:
        actor.load_state_dict(checkpoint["policy"]["ema"], strict=False)
    actor.net.requires_grad_(False)
    actor.norm.requires_grad_(False)
    model = RiserStepDynamics().cuda()
    model_weights = checkpoint.get("model")
    if args.step_model is not None:
        model_weights = torch.load(
            args.step_model, map_location="cpu", mmap=True, weights_only=True
        )
    elif "ema" not in checkpoint or model_weights is None:
        parser.error("An E6 checkpoint requires a separate step world model")
    model.load_state_dict(model_weights)
    args.output.mkdir(exist_ok=True, parents=True)
    steer = partial(steering, **COURSE_STEERING) if args.closed_loop else None
    evaluations = []

    def report(stage, policy):
        for seed in EVAL_SEEDS:
            trace = [] if args.closed_loop else None
            result = {
                "stage": stage,
                **evaluate(policy, config, stair, seed, command_fn=steer, trace=trace),
            }
            if trace is not None:
                qpos, levels, active, commands = (
                    torch.stack(values).cpu().numpy()
                    for values in zip(*trace, strict=True)
                )
                np.savez_compressed(
                    args.output / f"{stage}_{seed}.npz",
                    qpos=qpos,
                    levels=levels,
                    active=active,
                    commands=commands,
                )
            evaluations.append(result)
            print(
                json.dumps({k: v for k, v in result.items() if k != "per_episode"}),
                flush=True,
            )
        (args.output / "evaluations.json").write_text(
            json.dumps(evaluations, indent=2) + "\n"
        )

    report("before_training", actor)
    p = Pilot(actor, model, env, geo, 213, steer=steer)
    if args.closed_loop:
        report("mirror_only", p.ema)
    p.reset_training(torch.arange(env.num_envs, device=env.device))
    p.collect(32)
    for i in range(1, args.rounds + 1):
        p.collect(4)
        imag = p.update_actor(64, 16)
        if i % 20 == 0 or i == args.rounds:
            print(
                json.dumps(
                    {
                        "round": i,
                        "imagined_return": imag.item(),
                        "training_episodes": p.attempts,
                        "training_falls": p.falls,
                        "training_lateral_exits": p.exits,
                    }
                ),
                flush=True,
            )
    torch.save(
        {
            "actor": actor.state_dict(),
            "ema": p.ema.state_dict(),
            "model": model.state_dict(),
            "critic": p.critic.state_dict(),
            "config": config,
            "rounds": args.rounds,
            "steering": COURSE_STEERING if args.closed_loop else None,
        },
        args.output / "pilot.pt",
    )
    report("after_training", p.ema)


if __name__ == "__main__":
    main()
