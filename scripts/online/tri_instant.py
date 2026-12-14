"""Cross FPM coordinates and sampled patches at identical recorded states."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.replay import HISTORY
from scripts.online.tri_analyze import save
from scripts.online.tri_factor import SHA, environment, load
from scripts.online.tri_probe import act


def effects(dd, fd, df, ff):
    # First letter = coordinate source; second = window source.
    return {
        "coord_live_window": dd - fd,
        "coord_fixed_window": df - ff,
        "window_live_coord": dd - df,
        "window_fixed_coord": fd - ff,
        "joint": dd - ff,
        "interaction": dd - fd - df + ff,
    }


def fixed_coordinates(state, command, predicted, nominal):
    return nominal.expand_as(predicted), predicted


def fixed_query(state, command, predicted, nominal):
    return predicted, nominal.expand_as(predicted)


def instant(cp, actor, row, seed, source):
    size = source["active"].shape[1]
    e, geo, sensor = environment(cp, row, size, seed)
    raw = torch.as_tensor(source["state"], device=e.device)
    prev = torch.as_tensor(source["prev"], device=e.device)
    saved = torch.as_tensor(source["scan"], device=e.device)
    target = torch.as_tensor(source["target"], device=e.device)
    mask = torch.ones((size, HISTORY), device=e.device, dtype=torch.bool)
    out = []
    # The camera only exposes every fifth tick. No steps skipped in its frame history.
    for t in range(0, len(raw), 5):
        e.steps.fill_(t)
        live = sensor.observe(raw[t], e.steps, e.episode, t)
        if t < 75:
            continue
        torch.testing.assert_close(live, saved[t], rtol=0, atol=2e-6)
        refs = (
            sensor.rows[:, None] * sensor.capacity
            + (sensor.sequence[:, None] - sensor.lag) % sensor.capacity
        )
        state = unpack(raw[t])
        sensor.fpm_active.fill_(False)
        fixed = sensor.features(state, refs.int())[0].view(size, 2, 51)
        sensor.fpm_active.fill_(True)
        dd = live.view(size, 2, 51)
        sensor.center_policy = fixed_coordinates
        fd = sensor.features(state, refs.int())[0].view_as(dd)
        sensor.center_policy = fixed_query
        df = sensor.features(state, refs.int())[0].view_as(dd)
        sensor.center_policy = None
        torch.testing.assert_close(fd[..., :2], fixed[..., :2], atol=0, rtol=0)
        torch.testing.assert_close(fd[..., 2:], dd[..., 2:], atol=0, rtol=0)
        torch.testing.assert_close(df[..., :2], dd[..., :2], atol=0, rtol=0)
        torch.testing.assert_close(df[..., 2:], fixed[..., 2:], atol=0, rtol=0)
        hist = torch.stack(
            [
                proprioception(raw[k], e.joints.default, prev[k])
                for k in range(t - HISTORY + 1, t + 1)
            ],
            1,
        )
        cmd = geo.command(state)
        vals = [
            e.joints.targets(act(actor, hist, mask, cmd, x.flatten(1)))
            for x in (dd, fd, df, fixed)
        ]
        torch.testing.assert_close(vals[0], target[t], rtol=0, atol=2e-5)
        out.append({k: v.square().mean(1) for k, v in effects(*vals).items()})
    live = source["active"][75::5]
    metrics = {key: torch.stack([d[key] for d in out]).cpu().numpy() for key in out[0]}
    return [
        dict(
            row=row,
            trial=i // 6,
            kind=e.atlas.specs[i % 6][1].kind,
            frames=int(live[:, i].sum()),
            **{
                key: float(np.sqrt(val[live[:, i], i].mean()))
                for key, val in metrics.items()
            },
        )
        for i in range(size)
        if live[:, i].any()
    ]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rows", type=int, nargs="+", required=True)
    args = p.parse_args()
    meta = json.loads((args.source / "protocol.json").read_text())
    if meta["sha256"] != SHA:
        raise ValueError("Wrong checkpoint")
    cp, actor = load(args.checkpoint)
    args.out.mkdir(exist_ok=True, parents=True)
    for row in args.rows:
        with np.load(args.source / f"row{row}.npz") as z:
            records = instant(cp, actor, row, meta["seed"], dict(z))
        save(args.out / f"row{row}.csv", records)
        print(row, records[0], flush=True)


if __name__ == "__main__":
    main()
