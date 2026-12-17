"""M7.1 fixed paired regression + independent closed-loop test of stable steps."""

import json

import numpy as np
import pandas as pd
import torch
from m7_continuity import setup as regression_setup
from m7_events import events, lanes, projection
from m7_forks import GpuImaginedDepth, dynamics_step, frame, measure, new_model, perturb
from m7_score import scores
from m71_data import OUT, STEPS, proprioception, routes, setup, stack, unpack

D = OUT.parent / "m7_0d"
R = OUT.parent / "m7_0"
MODES = ["original", "control", "joint"]
KEYS = ["sole", "foot", "load", "vel", "cmd", "bad"]


def weights(step, cp, mode):
    return (
        cp["model"]
        if mode == "original"
        else torch.load(
            OUT / f"{mode}_{step}.pt", map_location="cpu", weights_only=True
        )
    )


def heldout(z, rows=(6, 13, 19)):
    # Space anchors from the end, without using either model's predictions.
    for j, d in lanes(z):
        last = len(d["bad"])
        for t, f, u, strong in reversed(events(d)):
            if (
                not strong
                or d["bad"][u]
                or t < 35
                or last - t < 60
                and last < len(d["bad"])
            ):
                continue
            if not 1.6 <= d["foot"][u, f, 0] < 6.4:
                continue
            if t + 90 > len(d["bad"]) and not d["bad"][-1]:
                continue
            yield {
                "j": j,
                "at": t - 10,
                "t": t,
                "f": f,
                "leg": f,
                "kind": z["kinds"][j % 18],
                "row": rows[j % 18 // 6],
                "trial": 0,
                "arm": 0,
                "pulse": 0,
                "dvx": 0.0,
                "dvy": 0.0,
                "case": "test",
            }
            last = t


def regression(step, row):
    m = json.loads((D / "regression.json").read_text())
    z = dict(np.load(R / f"{step}_{row}.npz"))
    with np.load(D / f"live_{step}_{row}.npz") as a:
        items = []
        for i, x in enumerate(a["cases"]):
            j, at, leg, t, f = map(int, x[:5])
            key = f"{step}_{row}_{j}_{x[6]}"
            for b in range(48):
                idx = i * 48 + b
                dx, dy = m["velocity_mps"][b // 3]
                items.append(
                    {
                        "j": j,
                        "at": at,
                        "t": t,
                        "f": f,
                        "leg": leg,
                        "kind": z["kinds"][j % 6],
                        "row": row,
                        "trial": b // 3,
                        "arm": b % 3,
                        "pulse": int(a["action_id"][idx]),
                        "dvx": dx,
                        "dvy": dy,
                        "case": key,
                    }
                )
        phys = {k: a["mj_" + k] for k in KEYS}
        ref = a["wm_foot"]
    selected = {x["case"] for x in m["cases"]}
    return z, items, phys, ref, selected


@torch.no_grad()
def simulate(step, z, items, env, *, modes=MODES, load=weights, trace_actions=False):
    cp, actor, e, geo, s = env
    n = len(items)
    info = pd.DataFrame(items)
    j, at = info.j.values, info["at"].values
    horizon = max(info.t - at) + 90

    def grab(key, k=0):
        return torch.as_tensor(z[key][np.maximum(0, at + k), j], device=e.device)

    raw = grab("raw")
    raw[:, 36:38] += raw.new_tensor(info[["dvx", "dvy"]].values)
    e.origins.copy_(raw.new_tensor(z["origins"][j]))
    e.steps.copy_(e.steps.new_tensor(at))
    e.route.copy_(raw.new_tensor(z["route"][j]))
    route = routes.snapshot(e)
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
    pulse = perturb(e, info.leg.values, info.pulse.values)
    c = routes.command(unpack(raw), route)
    for k in range(-199, 1):
        if k and not ((at + k >= 0) & ((at + k) % 5 == 0)).any():
            continue
        s.observe(
            grab("raw", k),
            e.steps + k,
            e.episode,
            200 + k,
            expose=e.steps + k >= 0,
            command=c,
        )
    refs = (
        s.rows[:, None] * s.capacity + (s.sequence[:, None] - s.lag) % s.capacity
    ).int()
    stamps = s.slot_ticks[refs].clone()
    refs.masked_fill_(s.sequence[:, None] < s.lag, -1)
    stamps.masked_fill_(refs < 0, -1000)
    slots = (horizon + 4) // 5
    scratch = (
        torch.arange(n * slots, device=e.device, dtype=torch.int32).reshape(n, slots)
        + s.live_slots
    )
    wm = new_model(e.device, cp["config"]).eval()
    for mode in modes:
        wm.load_state_dict(load(step, cp, mode))
        depth = GpuImaginedDepth(
            s,
            refs.clone(),
            stamps.clone(),
            torch.full_like(e.steps, 200),
            e.steps.clone(),
            None,
            scratch,
        )
        st = unpack(raw)
        before = grab("prev")
        h = hist
        log = []
        for i in range(horizon):
            c = routes.command(st, route, i)
            act = actor.transform(actor.mean(h, mask, c, depth(st, c)))
            if i < 8:
                act = act + pulse * float(np.sin(np.pi * (i + 1) / 9))
            target = e.joints.targets(act.clamp(-10, 10))
            st, _, force = dynamics_step(wm, geo, st, target, before, with_force=True)
            loc = st[0] - e.origins
            bad = (
                e.feedback_reward.termination(st, soft=False)
                | (loc[:, 0] < 0)
                | ((loc[:, 1] - 4).abs() > 3.85)
            )
            log.append(measure(e, geo, st, c, force[:, :, 2], bad))
            if trace_actions:
                log[-1]["control"] = target
            h = torch.cat((h[:, 1:], frame(st, e.joints.default, target)[:, None]), 1)
            before = target
        yield mode, stack(log)


def physical_velocity(z):
    # Both the imagined rollout and the physical loads refer to the successor.
    # Older archives contain only pre-step states. At a terminal tick the
    # velocity is unused, since the terminal check precedes progress scoring.
    raw = z["raw"]
    if "post_velocity" in z:
        state = raw.copy()
        state[:, :, 3:7] = z["post_orientation"]
        state[:, :, 36:42] = z["post_velocity"]
    else:
        state = np.concatenate((raw[1:], raw[-1:]))
    return np.stack(
        [projection(z["cmd"][:, i], state[:, i]) for i in range(state.shape[1])], 1
    )


def evaluate(
    step,
    row=None,
    *,
    modes=MODES,
    load=weights,
    directory=OUT,
    name="test",
    split="test",
    rows=(6, 13, 19),
    seed=None,
    trace_actions=False,
):
    if row is None:
        z = dict(np.load(directory / f"{name}_{step}.npz"))
        items = list(heldout(z, rows))
        env = setup(step, split, len(items), True, rows=rows, seed=seed)
        phys = None
    else:
        z, items, phys, ref, selected = regression(step, row)
        env = regression_setup(step, row, len(items), True)
    print("eval", step, row, len(items), flush=True)
    z["vel"] = physical_velocity(z)
    records = {}
    for mode, data in simulate(
        step, z, items, env, modes=modes, load=load, trace_actions=trace_actions
    ):
        if phys is not None and mode == "original":
            np.testing.assert_array_equal(ref, data["foot"])
        for ix, item in enumerate(items):
            if phys is not None and item["case"] not in selected:
                continue
            r = records.setdefault(ix, dict(item, step=step))
            j, t, f, at = [item[k] for k in ["j", "t", "f", "at"]]
            if trace_actions and phys is None:
                # Joint-target MAE before feedback, during supervision and beyond.
                for lo, hi in ((0, 1), (1, 8), (8, 32), (32, 72)):
                    ref_valid = z["active"][at + lo : at + hi, j]
                    value = np.nan
                    if len(ref_valid) == hi - lo and ref_valid.all():
                        value = np.abs(
                            data["control"][lo:hi, ix]
                            - z["target"][at + lo : at + hi, j]
                        ).mean()
                    r[f"{mode}MAE{hi}"] = value
            cut = at - 25
            for key, branch in [("mj", phys), (mode, data)]:
                if key + "Safe" in r:
                    continue
                if branch is None:
                    seq = {
                        k: z[k][cut : min(t + 90, int(z["active"][:, j].sum())), j]
                        for k in KEYS
                    }
                else:
                    seq = {
                        k: np.concatenate(
                            [z[k][cut:at, j], branch[k][: t - at + 90, ix]]
                        )
                        for k in KEYS
                    }
                stable, _c1, c3, safe, *_ = scores(seq, t - cut, f)
                r.update(
                    {
                        key + "K": stable,
                        key + "C3": c3,
                        key + "Safe": safe,
                        key + "Fall": int(seq["bad"].any()),
                    }
                )
            r[mode + "Err"] = int(r["mjSafe"] != r[mode + "Safe"])
            r[mode + "Optimistic"] = int(r[mode + "Safe"] > r["mjSafe"])
    d = pd.DataFrame(records.values())
    d.to_csv(directory / f"eval_{step}_{row or name}.csv", index=False)
    print(
        d.query("arm!=2").groupby("kind")[[m + "Err" for m in modes]].sum(), flush=True
    )

    return d


if __name__ == "__main__":
    for step, row in [(13000, 3), (13000, 7), (16000, 9), (17000, 9)]:
        evaluate(step, row)
    for step in STEPS:
        evaluate(step)
