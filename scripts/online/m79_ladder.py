"""Same interventions. Release physical feedback inputs one channel at a time."""

import gc
import math
import time

import numpy as np
import pandas as pd
import torch
from m76_audit import prepare
from m79_record import BASE, ROOT, cases

from research_a.models.rollout import mv, unpack
from research_a.online import btp_routes
from research_a.online.dynamics import dynamics_step
from research_a.online.policy import frame
from research_a.online.viability import options, rollout


def features(state, load, risk, cmd, target):
    v = torch.cat([mv(state[1].mT, state[3])[:, :2], state[4][:, 2:3]], 1)
    return {
        "load": load,
        "vel": v,
        "risk": risk,
        "cmd": cmd,
        "pos": state[0],
        "rot": state[1].flatten(1),
        "dq": state[5][:, :6] - state[5][:, 6:12],
        "target": target,
    }


def stack(log):
    return {k: torch.stack([r[k] for r in log]) for k in log[0]}


def score(r, k):
    return options(r["load"][k:], r["vel"][k:], r["cmd"][k:], r["risk"], 3)


@torch.no_grad()
def analyze(c):
    key = c["case"]
    actor, wm, geo, e, root, pulses, *_ = prepare(c)
    assert actor.single_frame
    k = c["K"] - c["at"]
    h = k + 90

    def expand(x):
        return x.repeat_interleave(16, 0)

    start = root()
    route = expand(start.route)
    directions = torch.as_tensor(np.load(BASE / f"{key}.npy"), device=e.device)
    all_runs = []
    for sign in [-1, 1]:
        with np.load(ROOT / f"{key}_{sign}.npz") as data:
            d = {
                field: torch.as_tensor(data[field], device=e.device)
                for field in data.files
            }
        torch.testing.assert_close(d["raw"][0], expand(start.raw))
        truth = stack(
            [
                features(
                    unpack(d["nxt"][i]),
                    d["load"][i],
                    d["risk"][i, :, 0],
                    d["cmd"][i],
                    d["target"][i],
                )
                for i in range(h)
            ]
        )
        # M7.5 projected velocity in yaw coordinates; the M7.6 training
        # objective uses body coordinates. Reproduce both on the same states.
        r = truth["rot"]
        yaw = torch.atan2(r[..., 3], r[..., 0])
        vx, vy = d["nxt"][..., 36:38].unbind(-1)
        yaw_v = torch.stack(
            (
                vx * yaw.cos() + vy * yaw.sin(),
                vy * yaw.cos() - vx * yaw.sin(),
                d["nxt"][..., 41],
            ),
            -1,
        )
        torch.testing.assert_close(
            score({**truth, "vel": yaw_v}, k), d["soft"], atol=1e-5, rtol=0.001
        )
        print(
            "body vs yaw", key, sign, (score(truth, k) - d["soft"]).abs().max().item()
        )
        runs = {"mj": truth}
        # Reset every tick, every four ticks, or never. Preserve the measured
        # control sequence exactly until the policy is deliberately released.
        modes = ["one", "four", "open", "actor", "route"]
        n = len(modes)
        prev = expand(start.previous).repeat(n, 1)
        state = unpack(d["raw"][0].repeat(n, 1))
        log = []
        for i in range(h):
            m = 2 if i % 4 == 0 else 1
            state = tuple(
                torch.cat([y.repeat(m, *([1] * (y.ndim - 1))), x[m * 256 :]])
                for x, y in zip(state, unpack(d["raw"][i]), strict=True)
            )
            if i:
                prev[: m * 256] = d["target"][i - 1].repeat(m, 1)
            measured = d["cmd"][i]
            cmd = torch.cat(
                [
                    measured.repeat(4, 1),
                    btp_routes.command(tuple(x[-256:] for x in state), route, i),
                ]
            )
            obs = frame(tuple(x[-512:] for x in state), e.joints.default, prev[-512:])
            a = actor.transform(
                actor.mean(obs[:, None], None, cmd[-512:], d["scan"][i].repeat(2, 1))
            )
            if i < 8:
                a += expand(sign * 0.08 * directions).repeat(2, 1) * math.sin(
                    math.pi * (i + 1) / 9
                )
            if k <= i < k + 8:
                a += pulses.flatten(0, 1).repeat(2, 1) * math.sin(
                    math.pi * (i - k + 1) / 9
                )
            target = torch.cat(
                [d["target"][i].repeat(3, 1), e.joints.targets(a.clamp(-10, 10))]
            )
            if i == 0:
                torch.testing.assert_close(
                    target[-512:], target[:512], atol=1e-5, rtol=1e-5
                )
            state, _, force = dynamics_step(
                wm, geo, state, target, prev, with_force=True
            )
            prev = target.clone()
            log.append(
                features(
                    state,
                    force[..., 2],
                    e.feedback_reward.termination(state, soft=True),
                    cmd,
                    target,
                )
            )
        batched = stack(log)
        for j, mode in enumerate(modes):
            runs[mode] = {
                field: v[:, j * 256 : (j + 1) * 256] for field, v in batched.items()
            }
        live = []

        def trace(i, state, cmd, load, target, live=live):
            r = features(
                state,
                load,
                e.feedback_reward.termination(state, soft=True),
                cmd,
                target,
            )
            live.append({field: expand(v) for field, v in r.items()} if i < k else r)

        value = rollout(
            actor,
            actor,
            wm,
            geo,
            e.joints,
            e.feedback_reward,
            root(),
            pulses,
            k,
            h,
            trace=trace,
            score_from=k,
            prefix_pulse=sign * 0.08 * directions,
        )
        runs["live"] = stack(live)
        torch.testing.assert_close(score(runs["live"], k), value.flatten())
        for r in runs.values():
            r["score"] = score(r, k)
            assert torch.isfinite(r["score"]).all()
        truth["safe"] = d["safe"]
        truth["bad"] = d["bad"].squeeze(-1).int().cumsum(0) > 0
        all_runs.append(runs)
    rows = []
    errors = []
    a, b = all_runs
    valid = ~(a["mj"]["bad"] | b["mj"]["bad"])
    for mode in a:
        for x, sgn in zip(all_runs, [-1, 1], strict=True):
            for j in range(16):
                s = slice(j * 16, j * 16 + 16)
                rows.append(
                    [
                        key,
                        mode,
                        sgn,
                        j + 16,
                        x[mode]["score"][s].mean().item(),
                        x["mj"]["safe"][s].sum().item(),
                    ]
                )
        for field in ("load", "dq", "pos", "target", "rot"):
            actual = b["mj"][field] - a["mj"][field]
            pred = b[mode][field] - a[mode][field]
            if field == "load":
                actual = actual.diff(dim=-1)
                pred = pred.diff(dim=-1)
            mask = valid & (actual.norm(dim=2) > (10 if field == "load" else 1e-5))
            align = (actual * pred).sum(2) > 0
            err = (
                (a[mode][field] - a["mj"][field]).square()
                + (b[mode][field] - b["mj"][field]).square()
            ).mean(2) / 2
            stats = (
                torch.stack(
                    [
                        mask.sum(1),
                        (mask & align).sum(1),
                        (err * valid).sum(1),
                        valid.sum(1),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
            errors.extend(
                [[key, mode, field, i + 1, i - k, *v] for i, v in enumerate(stats)]
            )
    pd.DataFrame(
        rows, columns=["case", "mode", "sign", "trial", "score", "safe"]
    ).to_csv(ROOT / f"{key}.score.csv", index=False)
    pd.DataFrame(
        errors,
        columns=[
            "case",
            "mode",
            "field",
            "tick",
            "offset",
            "eligible",
            "positive",
            "sse",
            "alive",
        ],
    ).to_csv(ROOT / f"{key}.err.csv", index=False)
    print(key, "done", flush=True)


if __name__ == "__main__":
    for case in cases():
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.perf_counter()
        analyze(case)
        print("seconds", time.perf_counter() - start_time, flush=True)
