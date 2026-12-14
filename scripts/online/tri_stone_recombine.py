"""P36. Replay identical planned controls across fixed-site terrain edits."""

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
from scripts.online.tri_probe import act, forecast, offsets
from scripts.online.tri_stone_lookahead import scene
from scripts.online.tri_stone_preview import PAIRS
from scripts.online.tri_stone_rank import capture
from scripts.online.tri_stone_shift import Rows
from scripts.online.tri_stone_shift_report import onset

FORK = 265
N = 64


def simulate(cp, actor, wm, src, out, seed, actions=None):
    original = actions is None
    pairs = PAIRS if original else [(-10 - a, b) for a, b in PAIRS]
    m = N * 6
    e, geo, sensor = course_environment(cp, scene(pairs), m, seed, True)
    e.contact_observer = observer = Rows(e)

    def grab(name, i=0):
        x = src[name][FORK + i]
        return x.repeat(6, *([1] * (x.ndim - 1)))

    raw = grab("state")
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(grab("prev")))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    hist = grab("hist")
    mask = torch.ones(m, HISTORY, dtype=torch.bool, device=e.device)
    for i in range(-70, 1, 5):
        e.steps.fill_(FORK + i)
        scan = sensor.observe(grab("state", i), e.steps, e.episode, FORK + i)
    k = torch.arange(m, device=e.device)
    order = (k // N + k % N) % 6
    if original:
        torch.testing.assert_close(scan, grab("scan"), atol=2e-6, rtol=0)
        pulse = offsets(e.joints, N, e.device)[:, order * N + k % N]
        plan = forecast(sensor, e, geo, actor, wm, hist, scan, pulse)
        actions = 4 * (plan["wm_target"] - e.joints.default)
        torch.testing.assert_close(
            e.joints.targets(actions), plan["wm_target"], rtol=0, atol=2e-7
        )
        # Give the sham the exact same controls even in case of batch rounding.
        for i in range(N):
            actions[:, i + ((5 - i) % 6) * N] = actions[:, i + ((-i) % 6) * N]
    st = unpack(raw)
    prev = grab("prev")
    model = []
    for u in actions:
        target = e.joints.targets(u)
        cmd = geo.command(st)
        st, p, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
        c = p[:, 70:72].sigmoid()
        r, _ = e.feedback_reward.score(st, cmd, c, target, prev, force)
        model.append(
            (
                st[0],
                geo.feet(st)[0],
                c,
                force,
                r,
                e.feedback_reward.termination(st, soft=False),
                target,
            )
        )
        prev = target
    live = torch.ones(m, dtype=torch.bool, device=e.device)
    logs = []
    short = []
    for j in range(1050 - FORK):
        if j:
            raw = e.state()
            prev = e.joints.from_controls(e.ctrl)
            hist = torch.cat(
                (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
            )
            scan = sensor.observe(raw, e.steps, e.episode, FORK + j)
        cmd = geo.command(unpack(raw))
        u = actions[j] if j < 32 else act(actor, hist, mask, cmd, scan)
        prev = e.joints.from_controls(e.ctrl)
        nxt, target, failed, done = e.step(u)
        if j < 32:
            st = unpack(nxt)
            contact = e.foot_forces[:, -1].norm(dim=-1) > 1
            r, _ = e.feedback_reward.score(
                st, cmd, contact.float(), target, prev, e.foot_forces.mean(1)
            )
            short.append((nxt[:, :3], geo.feet(st)[0], contact, r, target))
        logs.append(
            (live.clone(), e.passed.clone(), failed.clone(), observer.force.clone())
        )
        live &= ~(failed | done)
        if j % 100 == 0:
            print(seed, original, j, int(live.sum()), flush=True)
        if not live.any():
            break
    valid, passed, failed, force = [torch.stack(x).cpu().numpy() for x in zip(*logs)]
    assert np.isfinite(force).all() and len(short) == 32
    data = {}
    for records, names in [
        (model, "wm_pos wm_feet wm_contact wm_force wm_reward wm_failed wm_target"),
        (short, "pos feet contact reward target"),
    ]:
        for key, values in zip(names.split(), zip(*records), strict=True):
            data[key] = torch.stack(values).cpu().numpy()
    np.testing.assert_array_equal(data["target"], data["wm_target"])
    data.update(
        valid=valid,
        passed=passed,
        failed=failed,
        order=order.cpu().numpy(),
        state=grab("state").cpu().numpy(),
        prev=grab("prev").cpu().numpy(),
        warm=grab("warm").cpu().numpy(),
        origin=e.origins.cpu().numpy(),
        pairs=pairs,
        seed=seed,
        reach=onset(force, valid),
        steady=onset(force, valid, 35, 20),
        local=onset(force[:32], valid[:32], 35, 20),
        fz=force[:32, :, :, :, 1],
        top=np.array([[p.top for p in parts[2:152]] for parts, _ in e.atlas.tiles]),
    )
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(out / ("base.npz" if original else "edit.npz"), **data)
    return actions


@torch.no_grad()
def run(path, out, seed):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    src = capture(cp, actor, seed)
    actions = simulate(cp, actor, wm, src, out, seed)
    simulate(cp, actor, wm, src, out, seed, actions)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    run(**vars(p.parse_args()))
