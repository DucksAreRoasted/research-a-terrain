"""Paired five-second physical tracking checks with deterministic policy means."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from research_a.models.rollout import heading, mv, unpack
from research_a.online.collector import ColdActor, proprioception
from research_a.online.dynamics import FlatGeometry
from research_a.online.env import FlatG1
from research_a.online.replay import FRAME, HISTORY
from research_a.robots.g1 import CONTROL_DT

MODES = ("zero", "initial", "actor", "ema")
SPEEDS = (0.0, 0.2)
REPEATS = 32
STEPS = 250


@torch.no_grad()
def evaluate(checkpoint, *, probes=None, seed=2741, steps_limit=STEPS, speeds=SPEEDS):
    torch.manual_seed(checkpoint["config"]["seed"])
    linear = checkpoint["config"].get("linear_actions", False)
    initial = ColdActor(config=checkpoint["config"]).cuda()
    actors = [initial]
    for weights in [checkpoint["actor"], checkpoint["policy"]["ema"]]:
        actor = ColdActor(config=checkpoint["config"]).cuda()
        actor.load_state_dict(weights)
        actors.append(actor)
    probes = probes or {}
    if set(probes).intersection(MODES):
        raise ValueError("Probe names must be distinct from baseline modes")
    if not 1 <= steps_limit <= 1000:
        raise ValueError("Evaluation exceeds the physical episode limit")
    modes = (*MODES, *probes)
    actors.extend(factory(actors[1]) for factory in probes.values())
    size = REPEATS * len(speeds)
    e = FlatG1(len(modes) * size, foot_sensors=True, config=checkpoint["config"])
    e.joints.linear_actions = linear
    geo = FlatGeometry(e.model, e.device)
    rng = torch.Generator(device=e.device).manual_seed(seed)
    # Shared initial velocity perturbations. Row 0 is the exact default reset.
    disturbance = torch.randn(REPEATS, 2, device=e.device, generator=rng) * 0.01
    disturbance[0] = 0
    e.qvel[:, :2] = disturbance.repeat(len(modes) * len(speeds), 1)
    command = e.qpos.new_zeros(size, 3)
    command[:, 0] = e.qpos.new_tensor(speeds).repeat_interleave(REPEATS)
    hist = e.qpos.new_zeros(e.num_envs, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    prev = e.joints.from_controls(e.ctrl)
    state = e.state()
    feet = geo.feet(unpack(state))[0]
    initial_x = state[:, 0].clone()
    forward_m = torch.zeros_like(initial_x)
    last_foot = torch.full_like(e.steps, -1)
    alternations = torch.zeros_like(e.steps)
    air_steps = torch.zeros_like(feet[:, :, 0], dtype=torch.long)
    seen_contact = torch.zeros_like(air_steps, dtype=torch.bool)
    last_support_x = feet[:, :, 0].clone()
    alive = torch.ones_like(e.steps, dtype=torch.bool)
    sums = e.qpos.new_zeros(e.num_envs, 6)
    terminal = e.qpos.new_zeros(e.num_envs, 3)
    # Change only the command while keeping the entire observation fixed.
    alternate = command.clone()
    alternate[:, 0] = torch.where(command[:, 0] == 0, speeds[min(1, len(speeds)-1)], 0.0)
    response = e.qpos.new_zeros(e.num_envs)
    torque = wp.to_torch(e.sim.wp_data.qfrc_actuator)[:, 6:]
    quality = e.qpos.new_zeros(e.num_envs, 5)
    streak = torch.zeros_like(air_steps)
    longest = streak.clone()
    for t in range(steps_limit):
        hist = hist.roll(-1, 1)
        hist[:, -1] = proprioception(state, e.joints.default, prev)
        mask = (lag <= t).expand(size, -1)
        actions = [torch.zeros_like(prev[:size])]
        for net, h in zip(actors, hist.chunk(len(modes))[1:], strict=True):
            actions.append(initial.transform(net.mean(h, mask, command)))
            other = initial.transform(net.mean(h, mask, alternate))
            idx = len(actions) - 1
            ids = slice(idx * size, (idx + 1) * size)
            response[ids] += (other - actions[-1]).abs().mean(1) * alive[ids]
        if probes:
            ref = slice(3 * size, 4 * size)
            for i, net in enumerate(actors[3:], 4):
                same = initial.transform(net.mean(hist[ref], mask, command))
                diff = (same - actions[3]).abs().mean(1) * alive[ref]
                quality[i*size:(i+1)*size, int(t >= HISTORY-1)] += diff
        state, prev, fall, _ = e.step(torch.cat(actions))
        s = unpack(state)
        vel = mv(heading(s[1]).mT, s[3])[:, :2]
        err = (vel - command[:, :2].repeat(len(modes), 1)).norm(dim=1)
        current = geo.feet(s)[0]
        contact = e.loads[:, -1] > 35
        # Require a previous stance and 60 ms off the ground. Exclude
        # simultaneous landings and the terminal control frame.
        valid = alive & ~fall
        forward_m = torch.where(valid, state[:, 0] - initial_x, forward_m)
        landed = contact & seen_contact & (air_steps >= 3)
        advanced = current[:, :, 0] - last_support_x > 0.02
        single = valid & (landed.sum(1) == 1) & (landed & advanced).any(1)
        side = landed[:, 1].long()
        alternations += single & (last_foot >= 0) & (last_foot != side)
        last_foot = torch.where(single, side, last_foot)
        last_support_x = torch.where(contact, current[:, :, 0], last_support_x)
        air_steps = torch.where(contact, 0, air_steps + 1)
        seen_contact |= contact
        slip = (current - feet)[:, :, :2].norm(dim=-1) / CONTROL_DT
        streak = torch.where(valid[:, None] & contact & (slip > .2), streak + 1, 0)
        longest = torch.maximum(longest, streak)
        swing = ~contact & (air_steps >= 3)
        quality[:, 2] += state[:, 2] * alive
        quality[:, 3] += (current[:, :, 2] * swing).sum(1) * alive
        quality[:, 4] += swing.sum(1) * alive
        power = (torque * s[-1]).abs().sum(1)
        sums += (
            torch.stack(
                (
                    torch.ones_like(err),
                    err,
                    vel[:, 0],
                    (slip * contact).sum(1),
                    contact.sum(1),
                    power,
                ),
                1,
            )
            * alive[:, None]
        )
        feet = current
        # Keep only the first falling control frame, even as other worlds continue.
        first = alive & fall
        posture = torch.stack((state[:, 2], -s[1][:, 2, 0], vel[:, 0]), 1)
        terminal = torch.where(first[:, None], posture, terminal)
        alive &= ~fall
        if not alive.any():
            break
    if not torch.isfinite(sums).all():
        raise FloatingPointError("Nonfinite physical evaluation")
    for i, name in enumerate(modes):
        for j, speed in enumerate(speeds):
            start = i * size + j * REPEATS
            ids = slice(start, start + REPEATS)
            steps, err, vx, slip, count, power = sums[ids].sum(0).tolist()
            falls = (~alive[ids]).sum().item()
            z, pitch_sin, end_vx = (terminal[ids].sum(0) / max(1, falls)).tolist()
            ref_ids = slice(3*size+j*REPEATS, 3*size+(j+1)*REPEATS)
            counts = sums[ref_ids, 0]
            cold = counts.clamp_max(HISTORY-1).sum().item()
            full = counts.sum().item() - cold
            q = quality[ids].sum(0).tolist()
            yield {
                "cold_action_mae_vs_ema": q[0]/cold if i >= 4 else None,
                "full_action_mae_vs_ema": q[1]/full if i >= 4 and full else None,
                "height_m": q[2]/steps,
                "swing_sole_m": q[3]/q[4] if q[4] else None,
                "max_loaded_slip_s_above_0.2": longest[ids].max().item()*CONTROL_DT,
                "min_alternations": alternations[ids].min().item(),
                "iteration": checkpoint["iteration"],
                "mode": name,
                "speed": speed,
                "episodes": REPEATS,
                "falls": falls,
                "fall_height_m": z if falls else None,
                "fall_pitch_sin": pitch_sin if falls else None,
                "fall_vx": end_vx if falls else None,
                "duration_s": steps * CONTROL_DT / REPEATS,
                "forward_m": forward_m[ids].mean().item(),
                "alternating_landings": alternations[ids].float().mean().item(),
                "episodes_with_alternation": (alternations[ids] > 0).sum().item(),
                "velocity_error": err / steps,
                "vx": vx / steps,
                "command_action_mae": response[ids].sum().item() / steps,
                "slip_m_s": slip / max(count, 1),
                "power_w_50hz": power / steps,
            }


def flat_gate(rows):
    """Require tracking to beat every constant planar velocity on the two commands."""
    results = {(row["mode"], row["speed"]): row for row in rows}
    stop, go = SPEEDS
    standing, forward = (results["ema", speed] for speed in SPEEDS)
    # Triangle inequality: a command-independent constant velocity incurs
    # at least the command gap in summed Euclidean tracking error.
    return (
        max(standing["falls"], forward["falls"]) <= 1
        and forward["vx"] > max(0, standing["vx"])
        and standing["velocity_error"] + forward["velocity_error"] < go - stop
        and forward["velocity_error"]
        < min(results[mode, go]["velocity_error"] for mode in ("zero", "initial"))
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--extended", action="store_true", help="Also test 0.5 and 1 m/s")
    p.add_argument("--seed", type=int, default=2741)
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not STEPS <= args.steps <= 1000:
        p.error("Gate evaluation requires 250–1000 control steps")
    speeds = SPEEDS + (0.5, 1.0) if args.extended else SPEEDS
    rows = list(
        evaluate(checkpoint, seed=args.seed, steps_limit=args.steps, speeds=speeds)
    )
    for row in rows:
        print(json.dumps(dict(row, steps=args.steps, seed=args.seed), allow_nan=False))
    print(json.dumps({"flat_gate": flat_gate(rows)}))


if __name__ == "__main__":
    main()
