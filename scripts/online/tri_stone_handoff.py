"""P38. Separate the duration of open-loop control and of a lateral pulse."""

import argparse
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import new_model
from research_a.online.replay import HISTORY
from scripts.online.tri_factor import course_environment, load
from scripts.online.tri_probe import act
from scripts.online.tri_stone_flip import N, T, local_scene, plan
from scripts.online.tri_stone_rank import capture
from scripts.online.tri_stone_shift import Rows
from scripts.online.tri_stone_shift_report import onset

# (first live actor tick, first tick without residual). 28 means full pulse.
MODES = [(r, p) for r in (0, 12, 20, 32) for p in (0, 28)] + [
    (r, p) for p in (12, 20) for r in (p, 32)
]


def layout(seed):
    k = np.arange(N * len(MODES) * 2)
    slot = (k // N + k % N + seed) % (2 * len(MODES))
    r, p = np.array(MODES)[slot % len(MODES)].T
    return k % N, slot // len(MODES), r, p


def mix(tick, feedback, nominal, residual, release, stop):
    u = torch.where((tick < release)[:, None], nominal, feedback)
    return (u + residual * (tick < stop)[:, None]).clamp(-10, 10)


def simulate(cp, actor, src, base, seed, side, out):
    start, rep, r, p = layout(seed)
    m = len(start)
    e, geo, sensor = course_environment(cp, local_scene(side), m, seed, False)
    e.contact_observer = obs = Rows(e)

    def grab(key, t=T):
        return src[key][t][start]

    raw = grab("state")
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(grab("prev")))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    hist = grab("hist")
    mask = torch.ones(m, HISTORY, dtype=torch.bool, device=e.device)
    for tick in range(T - 70, T + 1, 5):
        e.steps.fill_(tick)
        scan = sensor.observe(grab("state", tick), e.steps, e.episode, tick)
    nominal = 4 * (base[:, start] - e.joints.default)
    pulse = torch.zeros_like(nominal)
    phase = torch.arange(1, 33, device=e.device).clamp_max(28)
    for name, sign in (("hip", 1), ("ankle", -1)):
        pulse[:, :, e.joints.names.index(f"left_{name}_roll_joint")] = (
            sign
            * side
            * 0.12
            * 4
            * torch.sin(torch.pi * phase / 28).clamp_min(0)[:, None]
        )
    release, stop = (torch.tensor(v, device=e.device) for v in (r, p))
    live = torch.ones_like(e.steps, dtype=torch.bool)
    log = []
    audit = []
    for j in range(1050 - T):
        if j:
            raw = e.state()
            prev = e.joints.from_controls(e.ctrl)
            hist = torch.cat(
                (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
            )
            scan = sensor.observe(raw, e.steps, e.episode, T + j)
        feedback = act(actor, hist, mask, geo.command(unpack(raw)), scan)
        u = (
            mix(j, feedback, nominal[j], pulse[j], release, stop)
            if j < 32
            else feedback
        )
        nxt, target, failed, done = e.step(u)
        if j < 32:
            audit.append(
                (
                    target,
                    geo.feet(unpack(nxt))[0] - e.origins[:, None],
                    nxt[:, :3] - e.origins,
                )
            )
        log.append(
            (
                live.clone(),
                failed.clone(),
                e.passed.clone(),
                obs.force[:, :, :, :4].clone(),
            )
        )
        live &= ~(done | failed)
        if j % 80 == 0:
            print(seed, side, j, int(live.sum()), flush=True)
        if not live.any():
            break
    valid, failed, passed, force = [torch.stack(x).cpu().numpy() for x in zip(*log)]
    assert np.isfinite(force).all() and len(audit) == 32
    length = valid.sum(0)
    end = length - 1
    assert ((failed | passed)[end, np.arange(m)] | (length == 1050 - T)).all()

    def contact(h, threshold, n):
        # The shared onset implementation expects ten rows.
        f = np.pad(force[:h], ((0, 0), (0, 0), (0, 0), (0, 0), (0, 6)))
        return onset(f, valid[:h], threshold, n)[:, :, :4]

    target, feet, body = [torch.stack(x).cpu().numpy() for x in zip(*audit)]
    data = {
        "start": start,
        "rep": rep,
        "release": r,
        "stop": p,
        "side": side,
        "seed": seed,
        "length": length,
        "passed": passed[end, np.arange(m)],
        "local": contact(32, 35, 20),
        "steady": contact(None, 35, 20),
        "reach": contact(None, 20, 3),
        "target": target,
        "feet": feet,
        "body": body,
        "base": base.cpu().numpy(),
        "state": grab("state").cpu().numpy(),
        "prev": grab("prev").cpu().numpy(),
        "warm": grab("warm").cpu().numpy(),
        "joints": [
            e.joints.names.index(f"left_{name}_roll_joint") for name in ("hip", "ankle")
        ],
        "limits": torch.stack([e.joints.lower, e.joints.upper]).cpu().numpy(),
    }
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(out / f"side{side}.npz", **data)
    print("saved", seed, side, flush=True)


@torch.no_grad()
def run(path, out, seed):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    src = capture(cp, actor, seed)
    base = plan(cp, actor, wm, src, seed)
    for side in (-1, 1):
        simulate(cp, actor, src, base, seed, side, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    run(**vars(p.parse_args()))
