"""Separate camera write errors from FPM and BTP query displacement."""

import gc
import math

import numpy as np
import pandas as pd
import torch
from m76_audit import prepare
from m79_ladder import features, score, stack
from m79_record import BASE, ROOT, cases

from research_a.models.rollout import unpack
from research_a.online import btp_routes
from research_a.online.dynamics import dynamics_step
from research_a.online.policy import frame
from research_a.online.viability import fork_depth


def expand(x):
    return x.repeat_interleave(16, 0)


@torch.no_grad()
def audit(case):
    key = case["case"]
    actor, wm, geo, e, make_root, pulses, *_ = prepare(case)
    direction = torch.tensor(np.load(BASE / f"{key}.npy"), device=e.device)
    k = case["K"] - case["at"]
    rows = []
    for sign in (-1, 1):
        with np.load(ROOT / f"{key}_{sign}.npz") as z:
            d = {
                name: torch.tensor(z[name], device=e.device)
                for name in ["raw", "cmd", "scan", "safe", "target"]
            }
        for mode in ["parity", "camera", "query", "fpm", "btp", "stale", "live"]:
            root = make_root()
            depth = root.depth
            depth.sensor.refresh_imagination = mode != "stale"
            state, route, prev = unpack(root.raw), root.route, root.previous
            history = []
            maxima = []
            for i in range(k + 90):
                if i == k:
                    depth = fork_depth(depth, 16)
                    state = tuple(expand(t) for t in state)
                    prev, route = expand(prev), expand(route)

                def observed(name, i=i, d=d):
                    return d[name][i, ::16] if i < k else d[name][i]

                real = unpack(observed("raw"))
                cmd = btp_routes.command(state, route, i)
                measured = observed("scan")
                if mode == "parity":
                    scan = depth(real, observed("cmd"))
                    maxima.append((scan - measured).abs().amax(0))
                    continue
                # One source controls where new exposures are written. The
                # other controls which body/foot poses read those frames.
                if mode in ("camera", "query"):
                    writer, reader = (
                        (real, state) if mode == "camera" else (state, real)
                    )
                    tick = depth.offset
                    depth(writer, cmd)
                    sensor = depth.sensor
                    now = depth.start + tick
                    refs = depth.refs.masked_fill(
                        depth.stamps < now[:, None] - sensor.max_age, -1
                    )
                    refs = sensor.visible_refs(depth.rows, now, depth.stamps, refs)
                    scan = sensor.query(
                        reader,
                        refs.contiguous(),
                        cmd if mode == "camera" else observed("cmd"),
                        ages=now[:, None] - depth.stamps,
                        offset=tick,
                    )
                else:
                    scan = depth(state, cmd)
                if mode == "fpm":
                    scan = torch.cat([scan[:, :200], measured[:, 200:]], 1)
                if mode == "btp":
                    scan = torch.cat([measured[:, :200], scan[:, 200:]], 1)
                obs = frame(state, e.joints.default, prev)
                a = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
                if i < 8:
                    a += sign * 0.08 * direction * math.sin(math.pi * (i + 1) / 9)
                if k <= i < k + 8:
                    a += pulses.flatten(0, 1) * math.sin(math.pi * (i - k + 1) / 9)
                target = e.joints.targets(a.clamp(-10, 10))
                state, _, force = dynamics_step(
                    wm, geo, state, target, prev, with_force=True
                )
                prev = target
                r = features(
                    state,
                    force[..., 2],
                    e.feedback_reward.termination(state, soft=True),
                    cmd,
                    target,
                )
                history.append(
                    {name: expand(t) for name, t in r.items()} if i < k else r
                )
            if mode == "parity":
                mx = torch.stack(maxima)
                print(
                    key,
                    sign,
                    "FPM BTP max diff",
                    mx[:, :200].max().item(),
                    mx[:, 200:].max().item(),
                    flush=True,
                )
                np.save(ROOT / f"{key}_{sign}.parity.npy", mx.cpu().numpy())
                continue
            r = stack(history)
            values = score(r, k).view(16, 16).mean(1)
            rms = (
                (r["target"][: k + 10] - d["target"][: k + 10])
                .square()
                .mean((0, 2))
                .sqrt()
                .view(16, 16)
                .mean(1)
            )
            for t in range(16):
                rows.append(
                    [
                        key,
                        mode,
                        t + 16,
                        sign,
                        values[t].item(),
                        rms[t].item(),
                        int(d["safe"].view(16, 16)[t].sum()),
                    ]
                )
    pd.DataFrame(
        rows, columns=["case", "mode", "trial", "sign", "score", "rms", "safe"]
    ).to_csv(ROOT / f"{key}.sensors.csv", index=False)


if __name__ == "__main__":
    for c in cases():
        gc.collect()
        torch.cuda.empty_cache()
        audit(c)
