"""Closed-loop WM audit on M7.5 probes. Does not optimize against regression cases."""

import json

import numpy as np
import pandas as pd
import torch
from m7_continuity import OUT, setup, stack
from m7_events import projection
from m7_forks import measure, perturb
from m7_score import scores

from research_a.models.rollout import unpack
from research_a.online import btp_routes as routes
from research_a.online.dynamics import new_model
from research_a.online.viability import Root, depth_start, rollout

SRC = OUT.parent / "m75/timing"
ROOT = OUT.parent / "m76"


@torch.no_grad()
def prepare(case, velocity=None):
    key = case["case"]
    step, row, lane, _ = key.split("_")
    step, row, lane = map(int, (step, row, lane))
    at, t = case["at"], case["K"]
    with np.load(OUT / f"{step}_{row}.npz") as a:
        z = {
            k: a[k][:, lane]
            for k in ("raw", "prev", "cmd", "foot", "load", "bad", "sole")
        }
        origin, route = a["origins"][lane], a["route"][lane]
    z["vel"] = projection(z["cmd"], z["raw"])
    if velocity is None:
        velocity = np.loadtxt(SRC / "velocities.csv", delimiter=",")[16:]
    n = len(velocity)
    cp, actor, e, geo, s = setup(step, row, n, True, branches=8)
    wm = new_model(e.device, cp["config"]).eval()
    wm.load_state_dict(cp["model"])

    def grab(name, k=0):
        return torch.as_tensor(z[name][at + k], device=e.device).expand(n, -1).clone()

    raw = grab("raw")
    raw[:, 36:38] += raw.new_tensor(velocity)
    e.origins.copy_(raw.new_tensor(origin))
    e.route.copy_(raw.new_tensor(route))
    e.steps.fill_(at)
    route = routes.snapshot(e)
    c = routes.command(unpack(raw), route)
    for i in range(-min(at, 199), 1):
        if not i or (at + i) % 5 == 0:
            s.observe(
                grab("raw", i) if i else raw, e.steps + i, e.episode, 200 + i, command=c
            )
    refs = (
        s.rows[:, None] * s.capacity + (s.sequence[:, None] - s.lag) % s.capacity
    ).int()
    stamps = s.slot_ticks[refs].clone()
    refs.masked_fill_(s.sequence[:, None] < s.lag, -1)
    stamps.masked_fill_(refs < 0, -1000)
    horizon = t - at + 90
    legs = np.repeat([0, 1], 8)
    probes = np.tile(np.arange(1, 9), 2)
    pulses = perturb(e, legs, probes)[None].expand(n, -1, -1)

    def root():
        return Root(
            raw, grab("prev"), route, depth_start(s, refs, stamps, e.steps, horizon)
        )

    return actor, wm, geo, e, root, pulses, velocity, z


@torch.no_grad()
def audit(case):
    key = case["case"]
    at, t, f = case["at"], case["K"], case["foot"]
    actor, wm, geo, e, make_root, pulses, velocity, z = prepare(case)
    horizon = t - at + 90
    n = len(velocity)
    legs = np.repeat([0, 1], 8)
    probes = np.tile(np.arange(1, 9), 2)
    rows = []
    for file in sorted(SRC.glob(key + "_*.csv")):
        offset = int(file.stem.split("_")[-1])
        split = t - at + offset
        root = make_root()
        log = []

        from types import SimpleNamespace

        view = SimpleNamespace(origins=e.origins[:1])

        def trace(i, state, cmd, load, target, split=split, view=view, log=log):
            bad = e.feedback_reward.termination(state, soft=False)
            if i < split:
                state = tuple(x.repeat_interleave(16, 0) for x in state)
                cmd, load, bad = (x.repeat_interleave(16, 0) for x in (cmd, load, bad))
            # Only the measured site positions need an origin; all worlds use the same tile.
            r = measure(view, geo, state, cmd, load, bad)
            r["bad"] = bad | (r["pos"][:, 0] < 0) | ((r["pos"][:, 1] - 4).abs() > 3.85)
            log.append(r)

        soft = (
            rollout(
                actor,
                actor,
                wm,
                geo,
                e.joints,
                e.feedback_reward,
                root,
                pulses,
                split,
                horizon,
                trace=trace,
                score_from=t - at,
            )
            .cpu()
            .numpy()
        )
        data = stack(log)
        for i in range(16 * n):
            d = {
                k: np.concatenate((z[k][at - 25 : at], data[k][:, i]))
                for k in ("load", "sole", "foot", "bad", "vel", "cmd")
            }
            safe = scores(d, t - at + 25, f)[3]
            rows.append(
                {
                    "case": key,
                    "offset": offset,
                    "trial": 16 + i // 16,
                    "leg": legs[i % 16],
                    "probe": probes[i % 16],
                    "pred": safe,
                    "soft": soft[i // 16, i % 16],
                }
            )
        print(key, offset, soft.mean(), flush=True)
    df = pd.DataFrame(rows)
    assert np.isfinite(df.soft).all()
    df.to_csv(ROOT / f"{key}.csv", index=False)


if __name__ == "__main__":
    cases = {}
    for case in sorted(
        json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"],
        key=lambda x: x["at"],
    ):
        cases.setdefault(case["case"].rsplit("_", 1)[0], case)
    ROOT.mkdir(exist_ok=True, parents=True)
    for case in cases.values():
        audit(case)
