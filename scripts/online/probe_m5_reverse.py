"""On flat terrain measure actual rear-strip visibility during one M5 reverse pulse."""

import argparse
import json

import torch
import train_terrain_wm as t
from evaluate_btp import load_policy

from research_a.models.rollout import heading
from research_a.online import btp_routes
from research_a.online.continuous_course import scaled_spec
from research_a.online.course_depth import DEPTH_AGE
from research_a.online.gpu_course_depth import memory_confidence


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    args = parser.parse_args()
    cp = torch.load(args.weights, map_location="cpu", weights_only=True)
    cfg = cp["config"]
    actor, btp = load_policy(cp, "cuda")
    name, spec = next(t.stage_specs("D", "validation", [5]))
    atlas = t.TerrainCourse([(name, scaled_spec(spec, 0))])
    n = 32
    e = t.TerrainG1(n, cfg, atlas, max_steps=500, seed=111)
    e.route[:, 9] = 1
    e.route[:, 10] = 4.0
    e.route[:, 11] = 0.30 / 0.34
    sensor = t.GpuCourseDepth(
        atlas,
        n,
        e.device,
        replay_capacity=0,
        representation=cfg.get("representation", "H"),
        forward_stride=cfg.get("forward_stride", 1),
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        btp=btp,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(True)
    history = e.qpos.new_zeros(n, t.HISTORY, t.FRAME)
    lag = torch.arange(t.HISTORY - 1, -1, -1, device=e.device)
    grid = e.qpos.new_tensor(
        [[x, y] for x in (-0.1, -0.2, -0.3, -0.4, -0.5) for y in (-0.15, 0, 0.15)]
    )
    data = []
    alive = torch.ones(n, device=e.device, dtype=torch.bool)
    for tick in range(325):
        raw = e.state()
        state = t.unpack(raw)
        prev = e.joints.from_controls(e.ctrl)
        history = torch.cat(
            (history[:, 1:], t.proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        cmd = btp_routes.command(state, btp_routes.snapshot(e))
        scan = sensor.observe(raw, e.steps, e.episode, tick, command=cmd)
        recent = sensor.sequence[:, None] - sensor.lag
        refs = (sensor.rows[:, None] * sensor.capacity + recent % sensor.capacity).int()
        ok = (
            (recent >= 0)
            & (sensor.slot_episodes[refs] == e.episode[:, None])
            & (sensor.slot_ticks[refs] >= tick - sensor.max_age)
        )
        xy = state[0][:, None, :2] + grid @ heading(state[1])[:, :2, :2].mT
        z, source = sensor.surfaces.read(
            refs.masked_fill(~ok, -1).contiguous(), xy.contiguous()
        )
        ages = tick - sensor.slot_ticks[refs]
        trust = memory_confidence(source, ages)
        fresh = (source >= 0) & (
            ages.gather(1, source.long().clamp_min(0)) <= DEPTH_AGE
        )
        mean = actor.mean(history, e.steps[:, None] >= lag, cmd, scan)
        raw2, _, failed, done = e.step(actor.transform(mean).clamp(-10, 10))
        alive &= ~(failed | done)
        nxt = t.unpack(raw2)
        vx = (nxt[1].mT @ nxt[3].unsqueeze(-1))[:, 0, 0]
        data.append(
            torch.stack(
                (
                    vx,
                    cmd[:, 0],
                    z.isfinite().float().mean(1),
                    alive.float(),
                    trust.mean(1),
                    fresh.float().mean(1),
                ),
                1,
            )
        )
    d = torch.stack(data).cpu()
    keep = d[299, :, 3].bool()
    result = {"n": n, "alive": int(keep.sum())}
    for key, a, b in [
        ("approach", 150, 200),
        ("early", 225, 250),
        ("late", 275, 300),
        ("hold", 225, 300),
    ]:
        mean = d[a:b, keep].mean((0, 1))
        result[key] = {
            "vx": float(mean[0]),
            "target": float(mean[1]),
            "rear_valid": float(mean[2]),
            "confidence": float(mean[4]),
            "fresh": float(mean[5]),
        }
    result["half_speed"] = int((d[225:300, keep, 0].mean(0) <= -0.15).sum())
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
