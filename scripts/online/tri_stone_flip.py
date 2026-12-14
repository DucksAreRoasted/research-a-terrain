"""P37. Symmetric local footholds with repeated left-leg action probes."""

import argparse
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.replay import HISTORY
from scripts.online.tri_factor import course_environment, load
from scripts.online.tri_probe import act, forecast
from scripts.online.tri_stone_lookahead import scene
from scripts.online.tri_stone_preview import PAIRS
from scripts.online.tri_stone_rank import capture
from scripts.online.tri_stone_shift import Rows
from scripts.online.tri_stone_shift_report import onset

CENTER = 4.015
N = 64
T = 265
ANGLES = (0, -0.06, 0.06, -0.12, 0.12)


def local_scene(side):
    atlas = scene(PAIRS)
    for parts, _ in atlas.tiles:
        y = parts[24].top[:, 1]
        y += CENTER + side * 0.13 - y.mean()
        assert parts[23].top[:, 1].max() < y.min() < y.max() < parts[25].top[:, 1].min()
    return atlas


def layout():
    k = np.arange(2 * N * len(ANGLES))
    slot = (k // N + k % N) % 10
    return k % N, slot % 5, slot // 5


def controls(e, base):
    start, action, _ = layout()
    u = (base[:, start] - e.joints.default) * 4
    phase = torch.arange(1, 33, device=e.device).clamp_max(28)
    pulse = (
        torch.sin(torch.pi * phase / 28).clamp_min(0)[:, None]
        * base.new_tensor(ANGLES)[action]
        * 4
    )
    for name, sign in (("hip", 1), ("ankle", -1)):
        u[:, :, e.joints.names.index(f"left_{name}_roll_joint")] += sign * pulse
    return u.clamp(-10, 10)


def plan(cp, actor, wm, src, seed):
    e, geo, sensor = course_environment(cp, scene(PAIRS), N, seed, True)
    state = src["state"][T]
    e.qpos.copy_(state[:, :36])
    e.qvel.copy_(state[:, 36:])
    e.ctrl.copy_(e.joints.controls(src["prev"][T]))
    for tick in range(T - 70, T + 1, 5):
        e.steps.fill_(tick)
        scan = sensor.observe(src["state"][tick], e.steps, e.episode, tick)
    torch.testing.assert_close(scan, src["scan"][T], rtol=0, atol=2e-6)
    return forecast(
        sensor, e, geo, actor, wm, src["hist"][T], scan, state.new_zeros(32, N, 29)
    )["wm_target"]


def simulate(cp, actor, wm, src, base, seed, side, out, release):
    start, action, rep = layout()
    m = len(start)
    pilot = release == 0
    e, geo, sensor = course_environment(cp, local_scene(side), m, seed, not pilot)
    e.contact_observer = obs = Rows(e)

    def grab(key, t=T):
        return src[key][t][start]

    raw = grab("state")
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(grab("prev")))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    u = controls(e, base)
    targets = e.joints.targets(u)
    data = {
        "start": start,
        "action": action,
        "rep": rep,
        "side": side,
        "seed": seed,
        "release": release,
    }
    if not pilot:
        hist = grab("hist")
        mask = torch.ones(m, HISTORY, dtype=torch.bool, device=e.device)
        for tick in range(T - 70, T + 1, 5):
            e.steps.fill_(tick)
            scan = sensor.observe(grab("state", tick), e.steps, e.episode, tick)
        model = []
        st = unpack(raw)
        prev = grab("prev")
        for target in targets[:release]:
            cmd = geo.command(st)
            st, p, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
            contact = p[:, 70:72].sigmoid()
            r, _ = e.feedback_reward.score(st, cmd, contact, target, prev, force)
            model.append(
                (
                    geo.feet(st)[0] - e.origins[:, None],
                    contact,
                    r,
                    e.feedback_reward.termination(st, soft=False),
                )
            )
            prev = target
        for k, x in zip(
            ("wm_feet", "wm_contact", "wm_reward", "wm_failed"),
            zip(*model),
            strict=True,
        ):
            data[k] = torch.stack(x).cpu().numpy()
    live = torch.ones_like(e.steps, dtype=torch.bool)
    log = []
    feet = []
    for j in range(32 if pilot else 1050 - T):
        if j and not pilot:
            raw = e.state()
            prev = e.joints.from_controls(e.ctrl)
            hist = torch.cat(
                (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
            )
            scan = sensor.observe(raw, e.steps, e.episode, T + j)
        v = (
            u[j]
            if pilot or j < release
            else act(actor, hist, mask, geo.command(unpack(raw)), scan)
        )
        nxt, target, failed, done = e.step(v)
        if j < 32:
            feet.append(geo.feet(unpack(nxt))[0] - e.origins[:, None])
        log.append((live.clone(), failed.clone(), e.passed.clone(), obs.force.clone()))
        live &= ~(done | failed)
        if j % 100 == 0:
            print(seed, side, release, j, int(live.sum()), flush=True)
        if not live.any():
            break
    valid, failed, passed, force = [torch.stack(x).cpu().numpy() for x in zip(*log)]
    assert np.isfinite(force).all()
    length = valid.sum(0)
    end = length - 1
    if not pilot:
        assert ((failed | passed)[end, np.arange(m)] | (length == 1050 - T)).all()
    data.update(
        length=length,
        passed=passed[end, np.arange(m)],
        local=onset(force[:32], valid[:32], 35, 20),
        steady=onset(force, valid, 35, 20),
        reach=onset(force, valid),
        fz=force[:32, :, :, 0, 1],
        feet=torch.stack(feet).cpu().numpy(),
        state=grab("state").cpu().numpy(),
        prev=grab("prev").cpu().numpy(),
        warm=grab("warm").cpu().numpy(),
        target=targets[: release or 32].cpu().numpy(),
        top=np.array([[p.top for p in parts[2:152]] for parts, _ in e.atlas.tiles]),
    )
    assert all(np.isfinite(v).all() for v in data.values())
    print(
        "local",
        side,
        [(data["local"][action == i, 0, 1] >= 0).sum().item() for i in range(5)],
        flush=True,
    )
    np.savez_compressed(out / f"side{side}.npz", **data)


@torch.no_grad()
def run(path, out, seed, pilot):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    if pilot:
        with np.load(pilot) as z:
            ix = np.where(z["order"] == 0)[0]
            ix = ix[np.argsort(ix % N)]
            assert int(z["seed"]) == seed
            src = {
                k: {T: torch.as_tensor(z[k][ix], device="cuda")}
                for k in ("state", "prev", "warm")
            }
            base = torch.as_tensor(z["target"][:, ix], device="cuda")
    else:
        src = capture(cp, actor, seed)
        base = plan(cp, actor, wm, src, seed)
    for side in (-1, 1):
        simulate(cp, actor, wm, src, base, seed, side, out, 0 if pilot else 32)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--pilot", type=Path)
    run(**vars(p.parse_args()))
