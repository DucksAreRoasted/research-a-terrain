"""P33. Cross physical and visual second rows before or after first support."""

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
from scripts.online.tri_stone_lookahead import scene
from scripts.online.tri_stone_shift import Rows
from scripts.online.tri_stone_shift_report import onset

PAIRS = [(a, b) for b in (0, -10) for a in (0, -10)] + [
    (a, b) for b in (-5, -12) for a in (-2, -8)
]
MODES = ("correct", "early", "late", "repeat")


def window(mode, tick):
    return ((mode == 1) & (tick < 215)) | ((mode == 2) & (220 <= tick < 270))


def design(rep):
    pairs = PAIRS[::-1] if rep else PAIRS
    d = pd.DataFrame(np.tile(pairs, (8 * len(MODES), 1)), columns=["r2", "r3"])
    d["trial"] = d.index // len(pairs) % 8
    d["rep"] = rep
    d["mode_id"] = (
        d.index // (8 * len(pairs)) + d.trial + d.index % len(pairs) + rep
    ) % len(MODES)
    d["mode"] = np.array(MODES)[d.mode_id]
    return pairs, d


@torch.no_grad()
def collect(cp, actor, source, out, rep):
    pairs, d = design(rep)
    n = len(d)
    atlas = scene(pairs)
    e, geo, sensor = course_environment(cp, atlas, n, 2910, False)
    mode = torch.as_tensor(d.mode_id.to_numpy(copy=True), device=e.device)
    alt = GpuCourseDepth(
        scene([(-10 - a, b) for a, b in pairs]),
        n,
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
    alt.fpm_active.fill_(True)
    first = torch.full_like(e.steps, 1050)
    peak = e.qpos.new_zeros(n)
    frames = torch.zeros_like(first)
    coord = e.qpos.new_zeros(())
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
    start = start.repeat(len(MODES), 1)
    block = n // len(MODES)
    e.ctrl[block:] = e.ctrl[:block].repeat(len(MODES) - 1, 1)
    e.qpos.copy_(start[:, :36])
    e.qpos[:, :3] += e.origins - e.origins.new_tensor([10.0, 0, 0])
    e.qvel.copy_(start[:, 36:])
    hist = e.qpos.new_zeros(n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    live = torch.ones_like(e.steps, dtype=torch.bool)
    logs = []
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

        if tick < 270:
            other = alt.observe(raw, e.steps, e.episode, tick)
            coord = torch.maximum(
                coord,
                (other.view(n, 2, 51)[:, :, :2] - scan.view(n, 2, 51)[:, :, :2])
                .abs()
                .max(),
            )
            v = act(actor, hist, mask, cmd, other)
            use = window(mode, tick) & live
            delta = (e.joints.targets(u) - e.joints.targets(v)).abs().amax(1) * use
            peak = torch.maximum(peak, delta)
            changed = delta > 0.001
            first = torch.where(changed & (first == 1050), tick, first)
            frames += changed.long()
            u = torch.where(use[:, None], v, u)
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

    assert coord.item() == 0 and peak.isfinite().all()
    d["first_ms"] = np.where(
        first.cpu().numpy() == 1050, np.nan, 20 * first.cpu().numpy()
    )
    d["peak_rad"] = peak.cpu().numpy()
    d["frames"] = frames.cpu().numpy()
    d["steps"] = length
    d["pass_route"] = passed[end, k]
    t = onset(force, valid)
    steady = onset(force, valid, 35, 20)
    for j in range(4):
        a = t[:, :, j]
        d[f"t{j + 1}_ms"] = np.where(a < 0, np.inf, a).min(1) * 2
        d[f"held{j + 1}"] = (steady[:, :, j] >= 0).sum(1)
    d.replace(np.inf, np.nan).to_csv(out / f"physical{rep}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("path", "source", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    cp, actor = load(args.path)
    args.out.mkdir(parents=True, exist_ok=False)
    for rep in (1, 0):
        collect(cp, actor, args.source, args.out, rep)
