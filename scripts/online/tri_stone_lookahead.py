"""P32. Cross rows two and three, then rerender the same reference trajectories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.replay import FRAME, HISTORY
from scripts.online.tri_factor import course_environment, load
from scripts.online.tri_probe import act
from scripts.online.tri_stone_shift import Rows, atlas_for
from scripts.online.tri_stone_shift_report import onset

PAIRS = [(a, b) for a in [-15, 0, -10] for b in [0, -10, -15]]
REF = PAIRS.index((0, 0))


def scene(pairs):
    atlas = atlas_for([0] * len(pairs), False)
    for (parts, _), pair in zip(atlas.tiles, pairs, strict=True):
        for row, cm in enumerate((-10, *pair)):
            for p in parts[2 + 15 * row : 17 + 15 * row]:
                p.top[:, 1] = (p.top[:, 1] + cm / 100).clip(0, 8)
                assert np.ptp(p.top[:, 1]) > 0.001
    return atlas


@torch.no_grad()
def collect(cp, actor, source, out, rep):
    pairs = PAIRS[::-1] if rep else PAIRS
    atlas = scene(pairs)
    n = 8 * len(pairs)
    e, geo, sensor = course_environment(cp, atlas, n, 2910, False)
    e.contact_observer = observer = Rows(e)
    ix = (
        pd.read_csv(source / "row9.csv")
        .query("kind=='stepping_stones' and mode=='none'")
        .sort_values("trial")
        .lane.to_numpy()
    )
    with np.load(source / "row9.npz") as z:
        start = torch.as_tensor(z["state0"][ix], device=e.device).repeat_interleave(
            len(pairs), 0
        )
    e.qpos.copy_(start[:, :36])
    e.qpos[:, :3] += e.origins - e.origins.new_tensor([10.0, 0, 0])
    e.qvel.copy_(start[:, 36:])
    hist = e.qpos.new_zeros(n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    live = torch.ones_like(e.steps, dtype=torch.bool)
    logs = []
    frames = []
    idx = torch.arange(8, device=e.device) * len(pairs) + REF
    for tick in range(1050):
        raw = e.state()
        hist = torch.cat(
            (
                hist[:, 1:],
                proprioception(raw, e.joints.default, e.joints.from_controls(e.ctrl))[
                    :, None
                ],
            ),
            1,
        )
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        mask = e.steps[:, None] >= lag
        cmd = geo.command(unpack(raw))
        u = act(actor, hist, mask, cmd, scan)
        if not rep and tick < 310:
            frames.append(
                tuple(
                    x[idx]
                    for x in (
                        raw,
                        hist,
                        mask,
                        cmd,
                        e.steps,
                        e.episode,
                        scan,
                        e.joints.targets(u),
                    )
                )
            )
        _, _, failed, done = e.step(u)
        logs.append(
            (live.clone(), e.passed.clone(), failed.clone(), observer.force.clone())
        )
        live &= ~(done | failed)
        if tick % 100 == 0:
            print(rep, tick, int(live.sum()), flush=True)
        if not live.any():
            break
    valid, passed, failed, force = [torch.stack(x).cpu().numpy() for x in zip(*logs)]
    assert np.isfinite(force).all()
    length = valid.sum(0)
    k = np.arange(n)
    end = length - 1
    assert (passed[end, k] | failed[end, k] | (length == 1050)).all()
    d = pd.DataFrame(np.tile(pairs, (8, 1)), columns=["r2", "r3"])
    d["trial"] = k // len(pairs)
    d["rep"] = rep
    d["steps"] = length
    d["pass_route"] = passed[end, k]
    t = onset(force, valid)
    steady = onset(force, valid, 35, 20)
    for j in range(4):
        a = t[:, :, j]
        d[f"t{j + 1}_ms"] = np.where(a < 0, np.inf, a).min(1) * 2
        d[f"held{j + 1}"] = (steady[:, :, j] >= 0).sum(1)
    d.replace(np.inf, np.nan).to_csv(out / f"physical{rep}.csv", index=False)
    if rep:
        return
    for pair in [(0, 0), (-10, 0), (0, -10), (-10, -10)]:
        print("replay", pair, flush=True)
        layout = pairs.copy()
        layout[REF] = pair
        s = GpuCourseDepth(
            scene(layout),
            8,
            e.device,
            replay_capacity=0,
            representation="H",
            forward_stride=cp["config"]["forward_stride"],
            query_layout="tgi",
            fpm_weights=cp["fpm"],
            command=geo.command,
            fpm_online=True,
            mark_unknown=True,
        )
        s.fpm_active.fill_(True)
        scans = []
        targets = []
        for tick, (raw, hist, mask, cmd, steps, episode, original, target) in enumerate(
            frames
        ):
            x = s.observe(raw, steps, episode, tick)
            scans.append(x.clone())
            targets.append(e.joints.targets(act(actor, hist, mask, cmd, x)))
        x = torch.stack(scans)
        y = torch.stack(targets)
        assert x.isfinite().all() and y.isfinite().all()
        if pair == (0, 0):
            print(
                "reference max errors",
                (x - torch.stack([f[-2] for f in frames])).abs().max().item(),
                (y - torch.stack([f[-1] for f in frames])).abs().max().item(),
                flush=True,
            )
        np.savez_compressed(
            out / f"vision{pair[0]}_{pair[1]}.npz",
            scan=x.cpu().numpy(),
            target=y.cpu().numpy(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("path", "source", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    cp, actor = load(args.path)
    args.out.mkdir(parents=True, exist_ok=False)
    for rep in (1, 0):
        collect(cp, actor, args.source, args.out, rep)
