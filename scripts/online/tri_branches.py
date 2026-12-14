"""Branch D8500 from recorded live course states. No post-fork labels enter forecasting."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import new_model
from research_a.online.replay import HISTORY
from scripts.online.tri_analyze import save
from scripts.online.tri_bias import compare, replay
from scripts.online.tri_factor import SHA, environment, load
from scripts.online.tri_probe import PULSES, H, act, forecast, offsets

TICKS = (150, 300, 450, 600, 750)


def branch(
    cp, actor, wm, row, seed, source, ticks, *, make_env=environment, forecast_only=None
):
    # Tile IDs must remain in their original order for simulation and termination.
    size = source["active"].shape[1]
    n = size * len(ticks)
    m = len(PULSES) * n
    e, geo, sensor = make_env(cp, row, m, seed, True)
    ix = np.tile(np.arange(size), len(ticks))
    at = np.repeat(ticks, size)
    keep = source["active"][at, ix]
    # For inactive lanes use safe padding, never included in statistics.
    starts = np.where(keep, at, 100)

    def grab(key, delta=0):
        arr = source[key][starts + delta, ix]
        return torch.as_tensor(arr, device=e.device).repeat(len(PULSES), 1)

    start, prev = grab("state"), grab("prev")
    e.qpos.copy_(start[:, :36])
    e.qvel.copy_(start[:, 36:])
    e.ctrl.copy_(e.joints.controls(prev))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    history = torch.stack(
        [
            proprioception(grab("state", k), e.joints.default, grab("prev", k))
            for k in range(1 - HISTORY, 1)
        ],
        1,
    )
    mask = torch.ones((m, HISTORY), device=e.device, dtype=torch.bool)
    # All forks have identical exposure phase. Re-render the 15 valid past/current frames.
    if sensor.noise_seed is not None or any(t % 5 for t in ticks):
        raise ValueError("Requires noiseless camera and aligned forks")
    for i in range(-70, 1, 5):
        e.steps.fill_(75 + i)
        scan = sensor.observe(grab("state", i), e.steps, e.episode, 75 + i)
    torch.testing.assert_close(scan, grab("scan"), rtol=0, atol=2e-6)
    impulse = offsets(e.joints, n, e.device)
    if forecast_only is not None:
        pred = forecast_only(sensor, e, geo, actor, wm, history, scan, impulse)
        torch.testing.assert_close(
            pred["wm_target"][0, :n], grab("target")[:n], atol=2e-5, rtol=0
        )
        return (
            [e.atlas.specs[i][1].kind for i in range(6)],
            keep,
            {
                k: v.cpu().numpy()
                for k, v in pred.items()
                if k.endswith(("_reward", "_failed", "_target"))
            },
        )
    pred = forecast(sensor, e, geo, actor, wm, history, scan, impulse)
    first = grab("target")
    torch.testing.assert_close(pred["wm_target"][0, :n], first[:n], atol=2e-5, rtol=0)
    logs = []
    for i in range(H):
        raw = e.state()
        before = e.joints.from_controls(e.ctrl)
        if i:
            history = torch.cat(
                (
                    history[:, 1:],
                    proprioception(raw, e.joints.default, before)[:, None],
                ),
                1,
            )
            scan = sensor.observe(raw, e.steps, e.episode, 75 + i)
        cmd = geo.command(unpack(raw))
        u = (act(actor, history, mask, cmd, scan) + impulse[i]).clamp(-10, 10)
        nxt, target, failed, _ = e.step(u)
        state = unpack(nxt)
        contact = e.foot_forces[:, -1].norm(dim=-1) > 1
        terms = {}
        reward, _ = e.feedback_reward.score(
            state,
            cmd,
            contact.float(),
            target,
            before,
            e.foot_forces.mean(1),
            terms=terms,
        )
        logs.append(
            {
                "reward": reward,
                "failed": failed,
                "target": target,
                "feet": geo.feet(state)[0],
                "contact": contact,
                "loaded": (e.loads[:, -1] >= 35),
                **{"real_" + k: v for k, v in terms.items()},
            }
        )
    z = {k: torch.stack([x[k] for x in logs]) for k in logs[0]}
    torch.testing.assert_close(z["target"][0], pred["wm_target"][0], atol=2e-5, rtol=0)
    closed = replay(e, geo, wm, start, prev, pred["wm_target"], z["contact"])
    forced = replay(e, geo, wm, start, prev, z["target"], z["contact"])
    z = {k: v.cpu().numpy() for k, v in {**pred, **z}.items()}
    np.testing.assert_allclose(closed["reward"], z["wm_reward"], atol=2e-5)
    np.testing.assert_array_equal(closed["failed"], z["wm_failed"])
    groups = np.where(keep, at * 10 + ix % 6, -1)
    stats = compare(z, closed, forced, n, groups=groups)
    cols = np.arange(n) + stats["choice"] * n
    base = np.arange(n)
    for name, arr in (("base", base), ("winner", cols)):
        stats[name + "_failed"] = z["failed"][:, arr].any(0).astype(int)
        stats[name + "_pred_failed"] = z["wm_failed"][:, arr].any(0).astype(int)
    stats["forced_ends"] = (
        (forced["failed"][:, cols] | forced["failed"][:, base]).any(0).astype(int)
    )
    stats["touchdowns"] = ((~z["loaded"][:-1, :n]) & z["loaded"][1:, :n]).sum((0, 2))
    stats["base_edge_cost"] = -z["real_hiking_edge"][:, :n].sum(0)
    stats["base_support_cost"] = -z["real_support"][:, :n].sum(0)
    records = [
        dict(
            row=row,
            kind=e.atlas.specs[i % 6][1].kind,
            trial=ix[i] // 6,
            tick=at[i],
            **{key: val[i] for key, val in stats.items()},
        )
        for i in np.flatnonzero(keep)
    ]
    return records, {**z, "keep": keep, "ticks": at, "lanes": ix}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rows", nargs="+", type=int, required=True)
    p.add_argument("--chunk", type=int, default=5)
    args = p.parse_args()
    meta = json.loads((args.source / "protocol.json").read_text())
    if meta["sha256"] != SHA:
        raise ValueError("Unexpected source")
    cp, actor = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    args.out.mkdir(exist_ok=True, parents=True)
    for row in args.rows:
        dest = args.out / f"row{row}.csv"
        if dest.exists():
            raise FileExistsError(dest)
        with np.load(args.source / f"row{row}.npz") as f:
            source = dict(f)
        records = []
        for i in range(0, len(TICKS), args.chunk):
            ticks = TICKS[i : i + args.chunk]
            rec, z = branch(cp, actor, wm, row, meta["seed"], source, ticks)
            records.extend(rec)
            np.savez_compressed(args.out / f"row{row}_{ticks[0]}.npz", **z)
            print(row, ticks, len(rec), np.mean([r["bias"] for r in rec]), flush=True)
        save(dest, records)


if __name__ == "__main__":
    main()
