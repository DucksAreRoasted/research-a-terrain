"""Two-stage physical interventions. Branch only after the monitored landing."""

import json

import numpy as np
import pandas as pd
import torch
import warp as wp
from m7_continuity import OUT, setup, stack
from m7_events import events, projection
from m7_forks import PULSES, measure, perturb
from m7_score import scores

from research_a.models.rollout import unpack
from research_a.online import btp_routes as routes
from research_a.online.collector import proprioception

ROOT = OUT.parent / "m75"
DELAY = 12
WIDTH = len(PULSES)


@torch.no_grad()
def experiment(case, velocities, *, offset=None, prefix=None, prefix_start=0, record=None):
    key = case["case"]
    step, row, lane, _ = key.split("_")
    step, row, lane = map(int, (step, row, lane))
    at, leg, t, f = (case[k] for k in ("at", "leg", "K", "foot"))
    with np.load(OUT / f"{step}_{row}.npz") as source:
        z = {
            k: source[k][:, lane]
            for k in ("raw", "prev", "warm", "cmd", "load", "sole", "foot", "bad")
        }
        origin = source["origins"][lane]
        route = source["route"][lane]
    z["vel"] = projection(z["cmd"], z["raw"])
    n = len(velocities) * 2 * WIDTH
    _, actor, e, geo, s = setup(step, row, n, True)

    def grab(k, i=0):
        return torch.as_tensor(z[k][at + i], device=e.device).expand(n, -1).clone()

    raw = grab("raw")
    raw[:, 36:38] += raw.new_tensor(velocities).repeat_interleave(2 * WIDTH, 0)
    e.tile.fill_(lane % 6)
    e.origins.copy_(raw.new_tensor(origin))
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.steps.fill_(at)
    e.ctrl.copy_(e.joints.controls(grab("prev")))
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    warm.copy_(grab("warm"))
    e.route.copy_(raw.new_tensor(route))
    hist = torch.stack(
        [
            proprioception(
                grab("raw", k) if k else raw, e.joints.default, grab("prev", k)
            )
            for k in range(-4, 1)
        ],
        1,
    )
    mask = torch.ones(n, 5, device=e.device, dtype=torch.bool)
    early = np.arange(n) // WIDTH % 2
    late = np.arange(n) % WIDTH
    first = perturb(e, np.full(n, leg), early * case["pulse"])
    second = perturb(e, np.full(n, 1 - f) if offset is None else early, late)
    if offset is not None:
        first.zero_()
    if prefix is not None:
        if (
            offset != 0
            or prefix.shape != (len(velocities), 29)
            or not 0 <= prefix_start <= t - at - 8
        ):
            raise ValueError("Expected one earlier action per trial, fork at K")
        first.copy_(first.new_tensor(prefix).repeat_interleave(2 * WIDTH, 0))
    initial = routes.command(unpack(raw), routes.snapshot(e))
    for k in range(-min(at, 199), 0):
        if (at + k) % 5 == 0:
            s.observe(grab("raw", k), e.steps + k, e.episode, 200 + k, command=initial)
    start = t - at + DELAY + 1
    if offset is not None:
        start = t - at + offset
    assert start >= 0
    log = []
    # Keep the ten copies exactly synchronized before branching, including
    # solver warmstart, camera poses and proprioceptive history.
    copies = WIDTH if offset is None else 2 * WIDTH
    parent = torch.arange(n, device=e.device) // copies * copies

    def common(x):
        return x.index_select(0, parent)

    for i in range(t - at + 90):
        raw = e.state()
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, 200 + i, command=cmd)
        act = actor.transform(actor.mean(hist, mask, cmd, scan))
        if prefix_start <= i < prefix_start + 8:
            act += first * float(np.sin(np.pi * (i - prefix_start + 1) / 9))
        if i == start:
            for x in (raw, hist, warm, scan, act):
                torch.testing.assert_close(x, common(x), rtol=0, atol=1e-6)
        if start <= i < start + 8:
            act += second * float(np.sin(np.pi * (i - start + 1) / 9))
        nxt, target, bad, _ = e.step(act.clamp(-10, 10))
        if i < start:
            for x in (e.qpos, e.qvel, e.ctrl, warm):
                x.copy_(common(x))
            nxt = common(nxt)
            target = common(target)
        rec = measure(e, geo, unpack(nxt), cmd, e.loads.mean(1), bad)
        if i < start:
            rec = {k: common(v) for k, v in rec.items()}
        if prefix is not None:
            rec["risk"] = e.feedback_reward.termination(unpack(nxt), soft=True)
        if record is not None:
            record(raw,cmd,scan,nxt,target,rec)
        log.append(rec)
        hist = torch.cat(
            (hist[:, 1:], proprioception(nxt, e.joints.default, target)[:, None]), 1
        )
    if prefix is not None:
        from research_a.online.viability import options

        start_idx = t - at
        soft = (
            options(
                *(
                    torch.stack([r[k] for r in log[start_idx:]])
                    for k in ("load", "vel", "cmd")
                ),
                torch.stack([r["risk"] for r in log]),
                transfers=3,
            )
            .cpu()
            .numpy()
        )
    data = stack(log)
    rows = []
    for ix in range(n):
        d = {
            k: np.concatenate((z[k][at - 25 : at], data[k][:, ix]))
            for k in ("load", "sole", "foot", "bad", "vel", "cmd")
        }
        expected = t - at + 25
        pre = {k: v[: start + 25] for k, v in d.items()}
        ev = events(pre)
        ready = not pre["bad"].any() and any(
            foot == f and strong and abs(tick - expected) <= 6
            for tick, foot, _, strong in ev
        )
        stable, c1, c3, safe, *_ = scores(d, expected, f)
        rows.append(
            {
                "case": key,
                "kind": case["kind"],
                "trial": ix // (2 * WIDTH),
                "early": int(early[ix]),
                "late": int(late[ix]),
                "ready": int(ready),
                "stable": stable,
                "c1": c1,
                "c3": c3,
                "safe": safe,
                "fall": int(d["bad"].any()),
            }
        )
    frame = pd.DataFrame(rows)
    assert frame.groupby(["early", "trial"]).ready.nunique().max() == 1
    if prefix is not None:
        frame["mj_soft"] = soft
        return frame.rename(columns={"early": "leg", "late": "probe"})
    if offset is None:
        frame.to_csv(ROOT / f"{key}.csv", index=False)
    else:
        frame = frame.rename(columns={"early": "leg", "late": "probe"}).drop(
            columns="ready"
        )
        frame["offset"] = offset
        frame.to_csv(ROOT / "timing" / f"{key}_{offset}.csv", index=False)
    print(
        key,
        frame.ready.sum() // WIDTH if offset is None else offset,
        frame.groupby("late" if offset is None else "probe").safe.sum().tolist(),
        flush=True,
    )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    reg = json.loads((OUT.parent / "m7_0d/regression.json").read_text())
    velocities = np.concatenate(
        [reg["velocity_mps"], np.random.default_rng(7501).uniform(-0.03, 0.03, (16, 2))]
    )
    np.savetxt(ROOT / "velocities.csv", velocities, delimiter=",")
    for item in reg["cases"]:
        experiment(item, velocities)
