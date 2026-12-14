"""P29 closed-loop execution on six full courses using causal 32-step forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import new_model
from research_a.online.foot_loads import FootLoads
from research_a.online.replay import FRAME, HISTORY
from scripts.online.tri_analyze import returns, save
from scripts.online.tri_branches import TICKS
from scripts.online.tri_factor import SHA, environment, load
from scripts.online.tri_origin_holdout import longitudinal
from scripts.online.tri_probe import act, forecast, offsets
from scripts.online.tri_resolution_collect import grid

MODES = ("none", "raw", "p20", "x4", "sham")


def choose(bank, mode):
    if (
        bank.shape != (4, 5, len(mode))
        or not np.isfinite(bank).all()
        or not np.isin(mode, [1, 2, 3]).all()
    ):
        raise ValueError("Expected 4 origins x 5 choices x active planners")
    scores = np.stack([bank[0], bank[2], bank.mean(0)])
    return scores.argmax(1)[mode - 1, np.arange(len(mode))]


def plan(e, geo, sensor, actor, wm, hist, scan, lanes, mode, maps):
    n = len(lanes)
    impulse = (
        offsets(e.joints, n, e.device)
        .reshape(32, 6, n, 29)[:, :5]
        .reshape(32, 5 * n, 29)
    )
    original = geo.wm_map
    scores = []
    try:
        for gridmap in maps:
            geo.wm_map = gridmap
            z = forecast(
                sensor, e, geo, actor, wm, hist, scan, impulse, lanes=lanes.repeat(5)
            )
            if not scores:
                target = z["wm_target"][0].reshape(5, n, 29)
            else:
                torch.testing.assert_close(
                    z["wm_target"][0].reshape(5, n, 29), target, atol=2e-6, rtol=0
                )
            scores.append(
                returns(
                    z["wm_reward"].cpu().numpy(), z["wm_failed"].cpu().numpy()
                ).reshape(5, n)
            )
    finally:
        geo.wm_map = original
    bank = np.stack(scores)
    bank -= bank[:, :1].copy()
    ids = choose(bank, mode[lanes.cpu().numpy()])
    idx = torch.as_tensor(ids, device=e.device)
    i = torch.arange(n, device=e.device)
    return impulse.reshape(32, 5, n, 29)[:, idx, i], target[idx, i], bank, ids


def route(cp, actor, wm, row, seed, repeats, out):
    n = 6 * repeats
    count = n * len(MODES)
    e, geo, sensor = environment(cp, row, count, seed, True)
    maps = list(longitudinal(geo.wm_map, grid(e.atlas, e.device, 1)).values())
    e.contact_observer = loads = FootLoads(e)
    for x in (e.qpos, e.qvel, e.ctrl, wp.to_torch(e.sim.wp_data.qacc_warmstart)):
        x[n:] = x[:n].repeat(4, 1)
    mode = (np.arange(count) // n + np.arange(count) % n // 6 + row) % 5
    planning = torch.as_tensor(np.isin(mode, [1, 2, 3]), device=e.device)
    state0 = e.state().cpu().numpy()
    hist = e.qpos.new_zeros(count, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    live = torch.ones_like(e.steps, dtype=torch.bool)
    passed, fallen, exited = [torch.zeros_like(live) for _ in range(3)]
    duration = torch.zeros_like(e.steps)
    distance, ms, edge = [e.qpos.new_zeros(count) for _ in range(3)]
    pulse = e.qpos.new_zeros(32, count, 29)
    last = -32
    decisions = {}
    for tick in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            [hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]], 1
        )
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        u = act(actor, hist, e.steps[:, None] >= lag, geo.command(unpack(raw)), scan)
        if tick in TICKS:
            lanes = (live & planning).nonzero().flatten()
            if len(lanes):
                p, target, bank, ids = plan(
                    e, geo, sensor, actor, wm, hist, scan, lanes, mode, maps
                )
                pulse.zero_()
                pulse[:, lanes] = p
                last = tick
                decisions[f"bank{tick}"] = bank
                decisions[f"lanes{tick}"] = lanes.cpu().numpy()
                decisions[f"ids{tick}"] = ids
                print(row, tick, len(lanes), flush=True)
        if tick - last < 32:
            u = (u + pulse[tick - last]).clamp(-10, 10)
        nxt, actual, failed, done = e.step(u)
        if last == tick:
            torch.testing.assert_close(actual[lanes], target, atol=2e-5, rtol=0)
        on = (loads.output[..., :3].sum(-1) >= 20) & live[:, None, None]
        distance += 2 * torch.where(on, loads.slip, 0).sum((1, 2))
        ms += 2 * on.sum((1, 2))
        edge -= live * e.feedback_reward.hiking_reward(
            e.feedback_reward.foot_motion(unpack(nxt))
        )
        duration += live.long()
        passed |= live & e.passed
        fallen |= live & e.fallen
        exited |= live & e.exited
        live &= ~(failed | done)
        if not live.any():
            break
    if (
        not all(torch.isfinite(v).all() for v in (distance, ms, edge))
        or (ms <= 0).any()
    ):
        raise ValueError("Invalid measurements")
    np.savez_compressed(out / f"row{row}.npz", mode=mode, state0=state0, **decisions)
    records = [
        {
            "row": row,
            "kind": e.atlas.specs[i % 6][1].kind,
            "trial": i % n // 6,
            "lane": i,
            "mode": MODES[mode[i]],
            "passed": int(passed[i]),
            "fell": int(fallen[i]),
            "exited": int(exited[i]),
            "steps": int(duration[i]),
            "mm": float(distance[i]),
            "ms": float(ms[i]),
            "edge": float(edge[i]),
        }
        for i in range(count)
    ]
    save(out / f"row{row}.csv", records)
    print("saved", row, flush=True)


@torch.no_grad()
def run(path, out, seed, repeats, rows):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(exist_ok=True, parents=True)
    meta = {
        "seed": seed,
        "repeats": repeats,
        "modes": list(MODES),
        "sha256": SHA,
        "ticks": list(TICKS),
    }
    protocol = out / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != meta:
        raise ValueError("Protocol mismatch")
    protocol.write_text(json.dumps(meta, indent=2) + "\n")
    for row in rows:
        if (out / f"row{row}.csv").exists():
            raise FileExistsError(row)
        torch.manual_seed(seed + row)
        route(cp, actor, wm, row, seed + row, repeats, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=2901)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    run(**vars(p.parse_args()))
