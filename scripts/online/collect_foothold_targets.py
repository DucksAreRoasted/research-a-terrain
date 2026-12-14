"""Measure next-contact center error on independent physical policy trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scripts.online import train_terrain_wm as m
from research_a.online.footholds import FootholdPredictor, foothold_input
from research_a.replay.fpm import touchdowns


@torch.no_grad()
def collect(args):
    ck = torch.load(args.actor, weights_only=True, mmap=True, map_location="cpu")
    rows = [1, 3, 5, 7, 8, 9] if args.split == "validation" else [0, 2, 4, 6]
    atlas = m.TerrainCourse(m.course_specs(args.split, rows))
    n = len(atlas.specs) * args.repeats
    e = m.TerrainG1(
        n,
        ck["config"],
        atlas,
        max_steps=args.steps,
        seed=args.seed,
        training=args.split == "train",
    )
    geo = m.CourseGeometry(e.model, e.device, e.surface)
    actor = m.StepActor(ck["config"]).cuda().eval()
    actor.load_state_dict(ck["ema"])
    fpm = FootholdPredictor().cuda().eval()
    fpm.load_state_dict(torch.load(args.weights, weights_only=True, map_location="cpu"))
    depth = m.GpuCourseDepth(atlas, n, e.device, replay_capacity=0, query_layout="feet")
    hist = e.qpos.new_zeros(n, m.HISTORY, m.FRAME)
    lag = torch.arange(m.HISTORY - 1, -1, -1, device=e.device)
    live = torch.ones(n, device=e.device, dtype=torch.bool)
    length = torch.zeros_like(e.steps)
    xs, poses, bases, feet, loads = [], [], [], [], []
    for tick in range(args.steps):
        raw = e.state()
        state = m.unpack(raw)
        cmd = geo.command(state)
        x = foothold_input(state, cmd)
        hist = torch.cat(
            (
                hist[:, 1:],
                m.proprioception(raw, e.joints.default, e.joints.from_controls(e.ctrl))[
                    :, None
                ],
            ),
            1,
        )
        obs = depth.observe(raw, e.steps, e.episode, tick)
        action = actor.transform(
            actor.mean(hist, e.steps[:, None] >= lag, cmd, obs)
        ).clamp(-10, 10)
        xs.append(x.cpu().numpy())
        poses.append(state[0][:, :2].cpu().numpy())
        bases.append(m.heading(state[1])[:, :2, :2].cpu().numpy())
        feet.append(geo.feet(state)[0][:, :, :2].cpu().numpy())
        following, _, bad, terminal = e.step(action)
        loads.append(e.loads.cpu().numpy())
        length += live.long()
        live &= ~(bad | terminal)
        if not live.any():
            break
    feet.append(geo.feet(m.unpack(following))[0][:, :, :2].cpu().numpy())
    xs, poses, bases, feet, loads = map(np.stack, (xs, poses, bases, feet, loads))
    data = []
    count_events = 0
    for i, L in enumerate(length.tolist()):
        D = loads.shape[2]
        events = touchdowns(loads[:L, i].reshape(-1, 2))
        target = np.zeros((L, 2, 2), np.float32)
        mask = np.zeros((L, 2), bool)
        for side, hits in enumerate(events):
            count_events += len(hits)
            start = np.arange(L)
            ix = hits.searchsorted(start * D, side="right")
            ok = ix < len(hits)
            t = hits[ix[ok]]
            k = t // D
            frac = (t % D)[:, None] / D
            # Force timestamps are 500 Hz. Interpolate 50 Hz sole positions at the detected tick.
            xy = (1 - frac) * feet[k, i, side] + frac * feet[k + 1, i, side]
            target[ok, side] = np.einsum(
                "ni,nij->nj", xy - poses[:L, i][ok], bases[:L, i][ok]
            )
            mask[ok, side] = True
        data.append((xs[:L, i], target, mask, np.full(L, i % len(atlas.specs))))
    x, y, valid, tile = [np.concatenate(c) for c in zip(*data)]
    pred = fpm(torch.from_numpy(x).cuda()).cpu().numpy()
    error = np.linalg.norm(pred - y, axis=-1)
    fixed = np.linalg.norm(np.array([[0, 0.11], [0, -0.11]]) - y, axis=-1)
    result = dict(
        events=count_events,
        rows=int(valid.sum()),
        mean_mm=float(error[valid].mean() * 1000),
        median_mm=float(np.median(error[valid]) * 1000),
        fixed_mm=float(fixed[valid].mean() * 1000),
    )
    print(json.dumps(result), flush=True)
    np.savez_compressed(
        args.output,
        x=x,
        y=y,
        valid=valid,
        tile=tile,
        split=args.split,
        metrics=json.dumps(result),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "validation"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--actor", default="feet/latest.pt")
    parser.add_argument("--weights", default="fpm.pt")
    parser.add_argument("--steps", type=int, default=550)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=213)
    collect(parser.parse_args())
