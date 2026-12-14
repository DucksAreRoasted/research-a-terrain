"""P34. Compare 32-step WM ranks against matched physical stone support."""

import argparse
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import new_model
from research_a.online.replay import FRAME, HISTORY
from scripts.online.tri_factor import course_environment, load
from scripts.online.tri_probe import act, forecast, offsets
from scripts.online.tri_stone_lookahead import scene
from scripts.online.tri_stone_preview import PAIRS
from scripts.online.tri_stone_shift import Rows

STARTS = (200, 265)


def capture(cp, actor, seed):
    n = 8 * len(PAIRS)
    e, geo, sensor = course_environment(cp, scene(PAIRS), n, seed, False)
    hist = e.qpos.new_zeros(n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    logs = []
    for tick in range(max(STARTS) + 1):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        u = act(actor, hist, e.steps[:, None] >= lag, geo.command(unpack(raw)), scan)
        logs.append(
            {
                "state": raw.clone(),
                "prev": prev.clone(),
                "hist": hist.clone(),
                "scan": scan.clone(),
                "warm": warm.clone(),
                "target": e.joints.targets(u),
            }
        )
        _, _, failed, done = e.step(u)
        assert not (failed | done).any()
        if tick % 100 == 0:
            print("source", tick, flush=True)
    return {k: torch.stack([z[k] for z in logs]) for k in logs[0]}


def collect(cp, actor, wm, src, out, tick, seed, *, full=False):
    count = 6
    n = 8 * len(PAIRS)
    m = count * n
    e, geo, sensor = course_environment(cp, scene(PAIRS), m, seed, True)
    e.contact_observer = observer = Rows(e)

    def grab(key, delta=0):
        x = src[key][tick + delta]
        return x.repeat(count, *([1] * (x.ndim - 1)))

    raw = grab("state")
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(grab("prev")))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    history = grab("hist")
    mask = torch.ones((m, HISTORY), device=e.device, dtype=torch.bool)
    for i in range(-70, 1, 5):
        e.steps.fill_(75 + i)
        scan = sensor.observe(grab("state", i), e.steps, e.episode, 75 + i)
    torch.testing.assert_close(scan, grab("scan"), rtol=0, atol=2e-6)

    pulse = offsets(e.joints, n, e.device)
    order = (
        torch.arange(m, device=e.device) // n + torch.arange(m, device=e.device) % n
    ) % count
    lanes = order * n + torch.arange(m, device=e.device) % n
    pulse = pulse[:, lanes]
    pred = forecast(sensor, e, geo, actor, wm, history, scan, pulse)
    torch.testing.assert_close(
        pred["wm_target"][0, order == 0], grab("target")[order == 0], atol=2e-5, rtol=0
    )
    print("matched", tick, flush=True)
    live = torch.ones(m, device=e.device, dtype=torch.bool)
    logs = []
    rewards = []
    extras = {}
    progress = []
    for j in range(1050 - tick):
        if j:
            raw = e.state()
            prev = e.joints.from_controls(e.ctrl)
            history = torch.cat(
                (history[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]),
                1,
            )
            scan = sensor.observe(raw, e.steps, e.episode, 75 + j)
        cmd = geo.command(unpack(raw))
        u = act(actor, history, mask, cmd, scan)
        if j < 32:
            u = (u + pulse[j]).clamp(-10, 10)
        prev = e.joints.from_controls(e.ctrl)
        nxt, target, failed, done = e.step(u)
        if j == 0:
            torch.testing.assert_close(target, pred["wm_target"][0], atol=2e-5, rtol=0)

        if full:
            progress.append(nxt[:, 0] - e.origins[:, 0])
            if j == 31:
                extras["terminal_state"] = nxt.cpu().numpy()
                extras["terminal_action"] = target.cpu().numpy()
        if full or j < 32:
            contact = e.foot_forces[:, -1].norm(dim=-1) > 1
            reward, _ = e.feedback_reward.score(
                unpack(nxt), cmd, contact.float(), target, prev, e.foot_forces.mean(1)
            )
            rewards.append(torch.where(live, reward, 0.0) if full else reward)
        logs.append(
            (live.clone(), e.passed.clone(), failed.clone(), observer.force.clone())
        )
        live &= ~(done | failed)
        if j % 100 == 0:
            print(tick, j, int(live.sum()), flush=True)
        if not live.any():
            break
    valid, passed, failed, force = [torch.stack(x).cpu().numpy() for x in zip(*logs)]
    assert len(rewards) == (len(valid) if full else 32) and np.isfinite(force).all()
    from scripts.online.tri_stone_shift_report import onset

    steady = onset(force, valid, 35, 20)
    reach = onset(force, valid)
    short = onset(force[:32], valid[:32], 35, 20)
    top = np.array([[p.top for p in parts[2:152]] for parts, _ in e.atlas.tiles])
    data = {k: v.cpu().numpy() for k, v in pred.items()}
    if full:
        extras["x"] = torch.stack(progress).cpu().numpy()
        extras["loaded"] = (force >= 35).any((3, 4)).sum(2).astype(np.uint8)
        data.update(extras)
    data.update(
        reward=torch.stack(rewards).cpu().numpy(),
        valid=valid,
        passed=passed,
        failed=failed,
        steady=steady,
        reach=reach,
        short=short,
        order=order.cpu().numpy(),
        top=top,
        origin=e.origins.cpu().numpy(),
        seed=seed,
        state=grab("state").cpu().numpy(),
    )
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(out / f"fork{tick}.npz", **data)


@torch.no_grad()
def run(path, out, seed, full=False):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    src = capture(cp, actor, seed)
    for tick in reversed(STARTS):
        collect(cp, actor, wm, src, out, tick, seed, full=full)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=3411)
    p.add_argument(
        "--full",
        action="store_true",
        help="Record full physical rewards and P35 diagnostics",
    )
    run(**vars(p.parse_args()))
