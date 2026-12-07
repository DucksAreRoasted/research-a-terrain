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
def evaluate(checkpoint):
    torch.manual_seed(checkpoint["config"]["seed"])
    initial = ColdActor().cuda()
    actors = [initial]
    for weights in [checkpoint["actor"], checkpoint["policy"]["ema"]]:
        actor = ColdActor().cuda()
        actor.load_state_dict(weights)
        actors.append(actor)
    size = REPEATS * len(SPEEDS)
    e = FlatG1(len(MODES) * size, foot_sensors=True)
    geo = FlatGeometry(e.model, e.device)
    rng = torch.Generator(device=e.device).manual_seed(2741)
    # Shared initial velocity perturbations. Row 0 is the exact default reset.
    disturbance = torch.randn(REPEATS, 2, device=e.device, generator=rng) * 0.01
    disturbance[0] = 0
    e.qvel[:, :2] = disturbance.repeat(len(MODES) * len(SPEEDS), 1)
    command = e.qpos.new_zeros(size, 3)
    command[:, 0] = e.qpos.new_tensor(SPEEDS).repeat_interleave(REPEATS)
    hist = e.qpos.new_zeros(e.num_envs, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    prev = e.joints.from_controls(e.ctrl)
    state = e.state()
    feet = geo.feet(unpack(state))[0]
    alive = torch.ones_like(e.steps, dtype=torch.bool)
    sums = e.qpos.new_zeros(e.num_envs, 6)
    # Change only the command while keeping the entire observation fixed.
    alternate = command.clone()
    alternate[:, 0] = SPEEDS[1] - command[:, 0]
    response = e.qpos.new_zeros(e.num_envs)
    torque = wp.to_torch(e.sim.wp_data.qfrc_actuator)[:, 6:]
    for t in range(STEPS):
        hist = hist.roll(-1, 1)
        hist[:, -1] = proprioception(state, e.joints.default, prev)
        mask = (lag <= t).expand(size, -1)
        actions = [torch.zeros_like(prev[:size])]
        for net, h in zip(actors, hist.chunk(len(MODES))[1:], strict=True):
            actions.append(net.mean(h, mask, command).tanh())
            other = net.mean(h, mask, alternate).tanh()
            idx = len(actions) - 1
            ids = slice(idx * size, (idx + 1) * size)
            response[ids] += (other - actions[-1]).abs().mean(1) * alive[ids]
        state, prev, fall, _ = e.step(torch.cat(actions))
        s = unpack(state)
        vel = mv(heading(s[1]).mT, s[3])[:, :2]
        err = (vel - command[:, :2].repeat(len(MODES), 1)).norm(dim=1)
        current = geo.feet(s)[0]
        contact = e.loads[:, -1] > 35
        slip = (current - feet)[:, :, :2].norm(dim=-1) / CONTROL_DT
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
        alive &= ~fall
        if not alive.any():
            break
    if not torch.isfinite(sums).all():
        raise FloatingPointError("Nonfinite physical evaluation")
    for i, name in enumerate(MODES):
        for j, speed in enumerate(SPEEDS):
            start = i * size + j * REPEATS
            ids = slice(start, start + REPEATS)
            steps, err, vx, slip, count, power = sums[ids].sum(0).tolist()
            yield {
                "iteration": checkpoint["iteration"],
                "mode": name,
                "speed": speed,
                "episodes": REPEATS,
                "falls": (~alive[ids]).sum().item(),
                "duration_s": steps * CONTROL_DT / REPEATS,
                "velocity_error": err / steps,
                "vx": vx / steps,
                "command_action_mae": response[ids].sum().item() / steps,
                "slip_m_s": slip / max(count, 1),
                "power_w_50hz": power / steps,
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    rows = list(evaluate(checkpoint))
    for row in rows:
        print(json.dumps(row, allow_nan=False))
    # Development gate for expansion beyond flat standing and straight commands.
    forward = rows[-1]
    passed = (
        all(x["falls"] <= 1 for x in rows[-2:])
        and forward["vx"] > 0
        and forward["velocity_error"]
        < min(rows[1]["velocity_error"], rows[3]["velocity_error"])
    )
    print(json.dumps({"flat_gate": passed}))


if __name__ == "__main__":
    main()
