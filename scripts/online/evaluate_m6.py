"""M6 frozen-EMA tests. A forward camera without history or fully blind."""

import argparse
import json
import math
from pathlib import Path

import torch

from research_a.models.rollout import heading, unpack
from research_a.online.collector import proprioception
from research_a.online.continuous_course import scaled_spec
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import TerrainCourse, TerrainG1, stage_specs
from scripts.online.evaluate_btp import load_policy

DIRECTIONS = (
    "forward",
    "left",
    "reverse",
    "right",
    "front_left",
    "rear_left",
    "rear_right",
    "front_right",
    "switch",
    "random_switch",
)


def commands(device, trials, generator):
    angles = (
        torch.tensor([0, 2, 4, -2, 1, 3, -3, -1, 0, 0], device=device) * math.pi / 4
    )
    a = angles[:, None, None].expand(-1, trials, 4).clone()
    a[-2] = a.new_tensor([0, math.pi / 2, math.pi, -math.pi / 2])
    init = torch.rand(trials, 1, generator=generator, device=device) * 2 * math.pi
    increments = 0.75 + torch.rand(trials, 3, generator=generator, device=device) * (
        2 * math.pi - 1.5
    )
    a[-1] = torch.cat((init, increments), 1).cumsum(1)
    return torch.stack((a.cos(), a.sin()), -1).flatten(0, 1)


@torch.no_grad()
def omni(cp, trials, seed):
    cfg = cp["config"]
    actor, btp = load_policy(cp, "cuda")
    name, spec = next(stage_specs("D", "validation", [5]))
    atlas = TerrainCourse([(name, scaled_spec(spec, 0))])
    count = trials * len(DIRECTIONS)
    n = 2 * count
    e = TerrainG1(n, cfg, atlas, max_steps=450, seed=seed)
    sensor = GpuCourseDepth(
        atlas,
        n,
        e.device,
        replay_capacity=0,
        representation="HC",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        btp=btp,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(True)
    gen = torch.Generator(device=e.device).manual_seed(seed)
    goals = commands(e.device, trials, gen).repeat(2, 1, 1)
    init = torch.rand((count, 3), device=e.device, generator=gen).repeat(2, 1) - 0.5
    e.qpos[:, :2] = 4 + 0.2 * init[:, :2]
    e.qpos[:, 3] = (init[:, 2] * math.pi).cos()
    e.qpos[:, 6] = (init[:, 2] * math.pi).sin()
    e.qvel.zero_()
    history = e.qpos.new_zeros(n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    alive = torch.ones(n, device=e.device, dtype=torch.bool)
    log = []

    def no_history(refs, xy):
        # Slot zero is always the most recent exposure. Exclude even this
        # exposure for the second condition, including BTP corridor queries.
        clipped = refs.clone()
        clipped[:, 1:] = -1
        clipped[count:, :] = -1
        return read(clipped, xy)

    read = sensor.surfaces.read
    sensor.surfaces.read = no_history
    motion = history.new_zeros(n, 5, 10) if actor.m8 else None
    for tick in range(400):
        raw = e.state()
        obs = proprioception(raw, e.joints.default, e.joints.from_controls(e.ctrl))
        history = torch.cat((history[:, 1:], obs[:, None]), 1)
        section = tick // 100
        unit = goals[:, section]
        old = goals[:, section - 1] if section else torch.zeros_like(unit)
        speed = 0.30 * torch.lerp(old, unit, min(1.0, (tick % 100) / 15))
        cmd = torch.cat((speed, torch.zeros_like(speed[:, :1])), 1)
        info = {}
        scan = sensor.observe(raw, e.steps, e.episode, tick, command=cmd, details=info)
        if actor.m8:
            from research_a.online.m8 import push
            motion = push(motion, obs[:, 38:67], e.loads.mean(1).masked_fill(e.steps[:, None] == 0, 0))
        mean = actor.mean(history, e.steps[:, None] >= lag, cmd, scan, motion)
        raw2, _, failed, done = e.step(actor.transform(mean).clamp(-10, 10))
        alive &= ~(failed | done)
        st = unpack(raw2)
        v = (heading(st[1]).mT @ st[3].unsqueeze(2))[:, :2, 0]
        along = (unit * v).sum(1)
        cross = (unit[:, 0] * v[:, 1] - unit[:, 1] * v[:, 0]).abs()
        valid = info["z"].isfinite().float().mean(1)
        log.append(torch.stack([along, cross, valid, alive.float()], 1))
        ids = (failed | done).nonzero().flatten()
        if ids.numel():
            e.reset(ids)
            e.qpos[ids, :2] = 4
            history[ids] = 0
            if actor.m8:
                motion[ids] = 0
    data = torch.stack(log).cpu().reshape(400, 2, len(DIRECTIONS), trials, 4)
    assert not data[:, 1, :, :, 2].any()
    results = {}
    for group, label in enumerate(("latest_frame", "blind")):
        results[label] = {}
        for i, name in enumerate(DIRECTIONS):
            d = data[:, group, i]
            keep = d[-1, :, 3].bool()
            # Report complete episodes separately; failed episodes never pass.
            parts = d.reshape(4, 100, trials, 4)[:, 40:]
            speeds = parts[:, :, :, 0].mean(1)
            results[label][name] = {
                "n": trials,
                "alive": int(keep.sum()),
                "all_segments_half": int(((speeds >= 0.15).all(0) & keep).sum()),
                "speed": float(speeds[:, keep].mean()) if keep.any() else None,
                "transverse_abs": float(parts[:, :, keep, 1].mean())
                if keep.any()
                else None,
                "coverage": float(d[:, keep, 2].mean()) if keep.any() else None,
                "segments": speeds[:, keep].mean(1).tolist() if keep.any() else [],
            }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights")
    p.add_argument("output", type=Path)
    p.add_argument("--trials", type=int, default=32)
    p.add_argument("--terrain", action="store_true")
    args = p.parse_args()
    cp = torch.load(args.weights, map_location="cpu", weights_only=True)
    seed = 111
    if args.terrain:
        from report_m5 import summarize
        from train_terrain_wm import evaluate

        actor, body = load_policy(cp, "cuda")
        rows = evaluate(
            actor,
            dict(cp["config"], m6=True),
            [1, 3, 5, 7, 9],
            1050,
            seed,
            repeats=4,
            actor_observation="pstm",
            pstm_backend="gpu",
            query_layout="tgi",
            fpm_weights=cp["fpm"],
            fpm_online=True,
            fpm_active=True,
            btp=body,
        )
        result = {"summary": summarize(rows), "outcomes": rows}
    else:
        result = omni(cp, args.trials, seed)
    args.output.write_text(
        json.dumps(
            dict(round=cp["round"], seed=seed, **result), allow_nan=False, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
