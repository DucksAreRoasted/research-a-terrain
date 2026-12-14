"""P39. Fork only after executing the same corrected left landing."""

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
from scripts.online.tri_stone_flip import N, T, local_scene, plan
from scripts.online.tri_stone_rank import capture
from scripts.online.tri_stone_shift import Rows
from scripts.online.tri_stone_shift_report import onset

MENU = (
    "baseline",
    "right_roll+",
    "right_roll-",
    "left_roll+",
    "left_roll-",
    "right_pitch+",
    "right_pitch-",
)


def layout(seed):
    k = np.arange(2 * len(MENU) * N)
    slot = (k // N + k % N + seed) % (2 * len(MENU))
    return k % N, slot % len(MENU), slot // len(MENU)


def pulses(joints, like, side, offset=25, delay=0):
    phase = torch.arange(1, 33, device=like.device)
    pulse = (phase - delay).clamp_min(0)
    envelope = torch.sin(torch.pi * pulse / 18).clamp_min(0) * (pulse < 18)
    tail = torch.sin(torch.pi * (offset + phase) / 28).clamp_min(0) * (
        phase < 28 - offset
    )
    u = like.new_zeros(32, len(MENU), 29)
    for name, sign in (("hip", 1), ("ankle", -1)):
        u[:, :, joints.names.index(f"left_{name}_roll_joint")] = (
            side * 0.12 * 4 * sign * tail[:, None]
        )
    for i, (leg, axis, amp) in enumerate(
        [("right", "roll", 0.12), ("left", "roll", 0.08), ("right", "pitch", 0.14)]
    ):
        for name, sign in (("hip", 1), ("ankle", -1)):
            k = joints.names.index(f"{leg}_{name}_{axis}_joint")
            u[:, 2 * i + 1, k] += 4 * sign * amp * envelope
            u[:, 2 * i + 2, k] -= 4 * sign * amp * envelope
    return u


def update(e, hist):
    raw = e.state()
    prev = e.joints.from_controls(e.ctrl)
    hist = torch.cat(
        (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
    )
    return raw, prev, hist


def prefix(cp, actor, src, base, seed, side, offset=25):
    fork = T + offset
    e, geo, sensor = course_environment(cp, local_scene(side), N, seed, False)
    e.contact_observer = obs = Rows(e)
    raw = src["state"][T]
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(src["prev"][T]))
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    warm.copy_(src["warm"][T])
    hist = src["hist"][T]
    mask = torch.ones(N, HISTORY, dtype=torch.bool, device=e.device)
    photos = {}
    for tick in range(T - 70, T + 1, 5):
        photos[tick] = src["state"][tick]
        e.steps.fill_(tick)
        scan = sensor.observe(photos[tick], e.steps, e.episode, tick)
    logs = []
    for j in range(offset):
        if j:
            raw, _, hist = update(e, hist)
            scan = sensor.observe(raw, e.steps, e.episode, T + j)
            if j % 5 == 0:
                photos[T + j] = raw
        u = (
            (base[j] - e.joints.default) * 4
            if j < 20
            else act(actor, hist, mask, geo.command(unpack(raw)), scan)
        )
        for name, sign in (("hip", 1), ("ankle", -1)):
            u[:, e.joints.names.index(f"left_{name}_roll_joint")] += (
                sign * side * 0.12 * 4 * np.sin(np.pi * (j + 1) / 28)
            )
        nxt, _, failed, done = e.step(u.clamp(-10, 10))
        assert not (failed | done).any()
        logs.append(
            (nxt, geo.feet(unpack(nxt))[0] - e.origins[:, None], obs.force.clone())
        )
    raw, prev, hist = update(e, hist)
    photos[fork] = raw
    scan = sensor.observe(raw, e.steps, e.episode, fork)
    states, feet, force = [torch.stack(x).cpu().numpy() for x in zip(*logs)]
    assert np.isfinite(force).all()
    live = np.ones((offset, N), bool)
    left = onset(force, live, 35, 20)[:, 0, 1]
    right = onset(force, live, 35, 20)[:, 1, 1:3]
    index = np.maximum(left, 0) // 10
    evidence = {
        "left": left,
        "prior_right": right,
        "touch_state": states[index, np.arange(N)],
        "touch_feet": feet[index, np.arange(N)],
        "state": raw.cpu().numpy(),
        "feet": feet[-1],
        "prev": prev.cpu().numpy(),
        "warm": warm.cpu().numpy(),
    }
    return photos, prev, hist, warm.clone(), scan, evidence


def branches(
    cp, actor, wm, snapshot, seed, side, out, horizon=32, offset=25, base=None, delay=0
):
    fork = T + offset
    photos, prev0, hist0, warm, scan0, data = snapshot
    start, action, rep = layout(seed)
    m = len(start)
    e, geo, sensor = course_environment(
        cp, local_scene(side), m, seed, True, horizon=horizon
    )
    e.contact_observer = obs = Rows(e)
    raw = photos[fork][start]
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(prev0[start]))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(warm[start])
    hist = hist0[start]
    mask = torch.ones(m, HISTORY, dtype=torch.bool, device=e.device)
    for tick in range(fork - 70, fork + 1, 5):
        e.steps.fill_(tick)
        scan = sensor.observe(photos[tick][start], e.steps, e.episode, tick)
    torch.testing.assert_close(scan, scan0[start], atol=2e-6, rtol=0)
    torch.testing.assert_close(e.state(), raw, atol=0, rtol=0)
    u = pulses(e.joints, raw, side, offset, delay)[:, action]
    plan = None
    if offset < 20:
        plan = (base[offset:20, start] - e.joints.default) * 4
        data.update(
            offset=offset,
            delay=delay,
            plan=plan.cpu().numpy(),
            refresh=sensor.refresh_imagination,
        )
        assert (data["left"] < 0).all() and (data["prior_right"] < 0).all()
    if horizon > 32:
        reference = forecast(sensor, e, geo, actor, wm, hist, scan, u, plan=plan)
        u = torch.cat([u, u.new_zeros(horizon - 32, m, 29)])
    pred = forecast(sensor, e, geo, actor, wm, hist, scan, u, plan=plan)
    if plan is not None:
        data["wm_pos"] = pred["wm_pos"].cpu().numpy()
    extra = []
    if horizon > 32:
        for key in reference:
            torch.testing.assert_close(
                pred[key][:32], reference[key], atol=2e-6, rtol=0
            )
        data.update(
            photos=torch.stack([photos[tick] for tick in range(fork - 70, fork + 1, 5)])
            .cpu()
            .numpy(),
            hist=hist0.cpu().numpy(),
            scan=scan0.cpu().numpy(),
            refresh=sensor.refresh_imagination,
        )
        forced = unpack(raw)
        last = prev0[start]
    live = torch.ones_like(e.steps, dtype=torch.bool)
    log = []
    audit = []
    for j in range(1050 - fork):
        if j:
            raw, _, hist = update(e, hist)
            scan = sensor.observe(raw, e.steps, e.episode, fork + j)
        v = (
            plan[j]
            if plan is not None and j < len(plan)
            else act(actor, hist, mask, geo.command(unpack(raw)), scan)
        )
        if j < 32:
            v = (v + u[j]).clamp(-10, 10)
        if horizon > 32 and j < horizon:
            prev = e.joints.from_controls(e.ctrl)
            cmd = geo.command(unpack(raw))
        nxt, target, failed, done = e.step(v)
        if j == 0:
            torch.testing.assert_close(target, pred["wm_target"][0], rtol=0, atol=2e-5)
        if horizon > 32 and j < horizon:
            c = (e.foot_forces[:, -1].norm(dim=-1) > 1).float()
            reward, _ = e.feedback_reward.score(
                unpack(nxt), cmd, c, target, prev, e.foot_forces.mean(1)
            )
            fcmd = geo.command(forced)
            forced, p, force = dynamics_step(
                wm, geo, forced, target, last, with_force=True
            )
            fc = p[:, 70:72].sigmoid()
            fr, _ = e.feedback_reward.score(forced, fcmd, fc, target, last, force)
            extra.append(
                (
                    torch.where(live, reward, 0.0),
                    failed,
                    fr,
                    e.feedback_reward.termination(forced, soft=False),
                    geo.feet(forced)[0] - e.origins[:, None],
                    fc,
                    forced[0],
                    (target - pred["wm_target"][j]).square().mean(1).sqrt(),
                    c,
                )
            )
            last = target
        if j < horizon:
            audit.append(
                (
                    nxt[:, :7],
                    nxt[:, 36:42],
                    geo.feet(unpack(nxt))[0] - e.origins[:, None],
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
        live &= ~(failed | done)
        if j % 80 == 0:
            print(
                seed,
                side,
                j,
                int(live.sum()),
                int((data["left"] >= 0).sum()),
                flush=True,
            )
        if not live.any() and (horizon == 32 or j + 1 >= horizon):
            break
    valid, failed, passed, force = [torch.stack(x).cpu().numpy() for x in zip(*log)]
    assert np.isfinite(force).all()
    length = valid.sum(0)
    end = length - 1
    assert ((failed | passed)[end, np.arange(m)] | (length == 1050 - fork)).all()
    force = np.pad(force, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 6)))
    if horizon > 32:
        assert len(extra) == horizon
        for key, x in zip(
            [
                "reward",
                "failed",
                "forced_reward",
                "forced_failed",
                "forced_feet",
                "forced_contact",
                "forced_pos",
                "action_rmse",
                "contact",
            ],
            zip(*extra),
            strict=True,
        ):
            data[key] = torch.stack(x).cpu().numpy()
        data["wm_pos"] = pred["wm_pos"].cpu().numpy()
    pose, vel, feet = [torch.stack(x).cpu().numpy() for x in zip(*audit)]
    data.update(
        seed=seed,
        side=side,
        start=start,
        action=action,
        rep=rep,
        length=length,
        passed=passed[end, np.arange(m)],
        steady=onset(force, valid, 35, 20)[:, :, :4],
        reach=onset(force, valid)[:, :, :4],
        pose=pose,
        vel=vel,
        actual_feet=feet,
        wm_feet=(pred["wm_feet"] - e.origins[None, :, None]).cpu().numpy(),
        wm_contact=pred["wm_contact"].cpu().numpy(),
        wm_reward=pred["wm_reward"].cpu().numpy(),
        wm_failed=pred["wm_failed"].cpu().numpy(),
        top=np.array([[p.top for p in parts[2:62]] for parts, _ in e.atlas.tiles]),
    )
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(out / f"side{side}.npz", **data)
    print("saved", seed, side, flush=True)


@torch.no_grad()
def run(path, out, seed, horizon=32, offset=25, paired=False):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    if paired:
        assert offset == 10 and horizon == 32
        (out / "late").mkdir()
    src = capture(cp, actor, seed)
    base = plan(cp, actor, wm, src, seed)
    for side in (-1, 1):
        snapshot = prefix(cp, actor, src, base, seed, side, offset)
        branches(cp, actor, wm, snapshot, seed, side, out, horizon, offset, base)
        if paired:
            branches(
                cp,
                actor,
                wm,
                snapshot,
                seed,
                side,
                out / "late",
                horizon,
                offset,
                base,
                delay=15,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--horizon", type=int, choices=(32, 64), default=32)
    p.add_argument("--offset", type=int, choices=(10, 25), default=25)
    p.add_argument("--paired", action="store_true")
    run(**vars(p.parse_args()))
