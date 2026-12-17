"""Counterfactual action pulses, independent velocity checks and frozen WM rollouts."""

import numpy as np
import torch
import warp as wp
from m7_continuity import OUT, ROWS, STEPS, setup, stack
from m7_events import events, lanes

from research_a.models.rollout import unpack
from research_a.online import btp_routes as routes
from research_a.online.collector import proprioception
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.gpu_course_depth import GpuImaginedDepth
from research_a.online.policy import frame

H = 100
PULSES = [
    "base",
    "pitch+",
    "pitch-",
    "roll+",
    "roll-",
    "flex+",
    "flex-",
    "ankle+",
    "ankle-",
    "sham",
]
TRIALS = [[0, 0], [0.02, 0], [-0.02, 0], [0, 0.02], [0, -0.02]]


def cases(z):
    cases = []
    for j, d in lanes(z):
        ev = events(d)
        good = [
            i
            for i, (t, f, u, strong) in enumerate(ev)
            if strong and 1.6 <= d["foot"][u, f, 0] < 6.4 and not d["bad"][u]
        ]
        if not good:
            continue
        fail = bool(d["bad"][-1])
        if fail:
            i = good[-1]
        elif j < 6 and d["passed"][-1]:
            i = good[len(good) // 2]
        else:
            continue
        t, f, u, _ = ev[i]
        windows = [("current", t - 10, f)]
        if fail:
            if i > 0 and t - ev[i - 1][0] <= 40:
                windows.append(("previous", ev[i - 1][0] - 10, ev[i - 1][1]))
            if u + 1 < len(d["bad"]) - 1:
                windows.append(("after", u + 1, 1 - f))
        for mode, at, leg in windows:
            if at >= 5:
                cases.append((j, at, leg, t, f, u, mode, int(fail), len(d["bad"])))
    return cases


def perturb(e, leg, p):
    a = e.qpos.new_zeros(len(p), 29)
    for side, name in enumerate(["left", "right"]):
        for k, pattern in enumerate(
            [
                {"hip_pitch": 0.06},
                {"hip_roll": 0.05},
                {"hip_pitch": -0.035, "knee": 0.07, "ankle_pitch": -0.035},
                {"ankle_pitch": 0.055},
            ],
            1,
        ):
            for joint, val in pattern.items():
                ix = e.joints.names.index(f"{name}_{joint}_joint")
                a[:, ix] += (
                    4
                    * val
                    * torch.as_tensor(
                        ((p == 2 * k - 1).astype(float) - (p == 2 * k))
                        * (leg == (1 - side if k == 4 else side)),
                        device=e.device,
                    )
                )
    return a


def measure(e, geo, state, cmd, load, bad):
    r = state[1]
    v = state[3]
    yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    c, s = yaw.cos(), yaw.sin()
    vel = torch.stack(
        (v[:, 0] * c + v[:, 1] * s, -v[:, 0] * s + v[:, 1] * c, state[4][:, 2]), 1
    )
    return {
        "pos": state[0] - e.origins,
        "foot": geo.points(state).mean(-2) - e.origins[:, None],
        "sole": geo.support_fraction(state),
        "load": load,
        "cmd": cmd,
        "vel": vel,
        "bad": bad,
    }


@torch.no_grad()
def chunk(step, row, z, group, file, *, validate=None):
    B = len(group)
    trials = (
        TRIALS
        if validate is None
        else np.random.default_rng(9701).uniform(-0.03, 0.03, (16, 2))
    )
    arms = 10 if validate is None else 3
    N = B * len(trials) * arms
    horizon = H if validate is None else max(x[3] - x[1] + 90 for x in group)
    cp, actor, e, geo, s = setup(step, row, N, True)
    wm = new_model(e.device, cp["config"])
    wm.load_state_dict(cp["model"])
    wm.eval()
    j, at, leg = [np.repeat([c[i] for c in group], N // B) for i in range(3)]
    p = (
        np.arange(N) % len(PULSES)
        if validate is None
        else np.array([[0, k, 9] for k in validate])
        .repeat(len(trials), axis=0)
        .flatten()
    )

    def grab(key, delta=0):
        return torch.as_tensor(z[key][np.maximum(at + delta, 0), j], device=e.device)

    raw = grab("raw")
    raw[:, 36:38] += raw.new_tensor(trials).repeat_interleave(arms, 0).repeat(B, 1)
    e.tile.copy_(e.tile.new_tensor(j % 6))
    e.origins.copy_(raw.new_tensor(z["origins"][j]))
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.steps.copy_(e.steps.new_tensor(at))
    prev = grab("prev")
    e.ctrl.copy_(e.joints.controls(prev))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    e.route.copy_(raw.new_tensor(z["route"][j]))
    hist = torch.stack(
        [
            proprioception(
                grab("raw", k) if k else raw, e.joints.default, grab("prev", k)
            )
            for k in range(-4, 1)
        ],
        1,
    )
    mask = torch.ones(N, 5, device=e.device, dtype=torch.bool)
    pulse = perturb(e, leg, p)
    route = routes.snapshot(e)
    cmd = routes.command(unpack(raw), route)
    for k in range(-199, 1):
        if k and not ((at + k >= 0) & ((at + k) % 5 == 0)).any():
            continue
        initial = s.observe(
            grab("raw", k),
            e.steps + k,
            e.episode,
            200 + k,
            expose=e.steps + k >= 0,
            command=cmd,
        )
    refs = (
        s.rows[:, None] * s.capacity + (s.sequence[:, None] - s.lag) % s.capacity
    ).int()
    stamps = s.slot_ticks[refs].clone()
    refs.masked_fill_(s.sequence[:, None] < s.lag, -1)
    stamps.masked_fill_(refs < 0, -1000)
    slots = (horizon + 4) // 5
    scratch = (
        torch.arange(N * slots, device=e.device, dtype=torch.int32).reshape(N, slots)
        + s.live_slots
    )
    depth = GpuImaginedDepth(
        s, refs, stamps, torch.full_like(e.steps, 200), e.steps.clone(), None, scratch
    )
    logs = {}
    for mode in ["wm", "mj"]:
        st = unpack(raw)
        before = prev
        h = hist
        log = []
        for i in range(horizon):
            c = (
                routes.command(st, route, i)
                if mode == "wm"
                else routes.command(st, routes.snapshot(e))
            )
            scan = (
                depth(st, c)
                if mode == "wm"
                else (
                    initial
                    if not i
                    else s.observe(e.state(), e.steps, e.episode, 200 + i, command=c)
                )
            )
            if i == 0:
                logs[mode + "_scanerr"] = (
                    (scan - grab("scan")).abs().amax(1).cpu().numpy()
                )
            act = actor.transform(actor.mean(h, mask, c, scan))
            if i == 0:
                logs[mode + "_acterr"] = (
                    (act.clamp(-10, 10) - grab("act")).abs().amax(1).cpu().numpy()
                )
            if i < 8:
                act = act + pulse * float(np.sin(np.pi * (i + 1) / 9))
            act = act.clamp(-10, 10)
            if mode == "wm":
                target = e.joints.targets(act)
                st, _, force = dynamics_step(
                    wm, geo, st, target, before, with_force=True
                )
                loc = st[0] - e.origins
                bad = (
                    e.feedback_reward.termination(st, soft=False)
                    | (loc[:, 0] < 0)
                    | ((loc[:, 1] - 4).abs() > 3.85)
                )
                load = force[:, :, 2]
                feat = frame(st, e.joints.default, target)
            else:
                nxt, target, bad, _ = e.step(act)
                st = unpack(nxt)
                load = e.loads.mean(1)
                feat = proprioception(nxt, e.joints.default, target)
            rec = measure(e, geo, st, c, load, bad)
            if mode == "mj" and validate is not None:
                rec["raw"] = nxt
            log.append(rec)
            h = torch.cat((h[:, 1:], feat[:, None]), 1)
            before = target
        logs.update({mode + "_" + k: v for k, v in stack(log).items()})
    print(
        file,
        N,
        "initial scan and action offsets",
        logs["mj_scanerr"][:: N // B].max(),
        logs["mj_acterr"][:: N // B].max(),
        flush=True,
    )
    np.savez(file, cases=np.array(group), action_id=p, **logs)


def run():
    for step in STEPS:
        for row in ROWS:
            path = OUT / f"{step}_{row}.npz"
            if not path.exists():
                continue
            with np.load(path) as a:
                z = dict(a)
            items = cases(z)
            for start in range(0, len(items), 8):
                file = OUT / f"fork_{step}_{row}_{start}.npz"
                if not file.exists():
                    chunk(step, row, z, items[start : start + 8], file)


if __name__ == "__main__":
    run()
