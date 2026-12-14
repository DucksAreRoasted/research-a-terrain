"""P30: recover P29 stepping-stone trajectories and fork synchronized timing probes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import new_model
from research_a.online.foot_loads import FootLoads
from research_a.online.replay import FRAME, HISTORY
from scripts.online.tri_factor import environment, load
from scripts.online.tri_origin_closed import predict
from scripts.online.tri_probe import act, offsets

STARTS = np.arange(100, 231, 5)


def capture(cp, actor, source, out):
    d = pd.read_csv(source / "row9.csv")
    ix = (
        d.query("kind=='stepping_stones' and mode=='none'")
        .sort_values("trial")
        .lane.to_numpy(copy=True)
    )
    assert len(ix) == 8 and (ix % 6 == 3).all()
    e, geo, sensor = environment(cp, 9, len(d), 2910, True)
    e.contact_observer = FootLoads(e)
    with np.load(source / "row9.npz") as z:
        initial = torch.as_tensor(z["state0"], device=e.device)
        e.qpos.copy_(initial[:, :36])
        e.qvel.copy_(initial[:, 36:])
        ids = np.zeros(len(d), int)
        ids[z["lanes150"]] = z["ids150"]
    pulse = offsets(e.joints, 1, e.device)[:, ids]
    hist = e.qpos.new_zeros(len(d), HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    logs = []
    for tick in range(245):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        u = act(actor, hist, e.steps[:, None] >= lag, geo.command(unpack(raw)), scan)
        if 150 <= tick < 182:
            u = (u + pulse[tick - 150]).clamp(-10, 10)
        row = {
            "state": raw[ix],
            "prev": prev[ix],
            "hist": hist[ix],
            "scan": scan[ix],
            "warm": warm[ix],
        }
        nxt, target, failed, _ = e.step(u)
        st = unpack(nxt[ix])
        reasons = {}
        e.feedback_reward.termination(st, soft=False, reasons=reasons)
        row.update(
            target=target[ix],
            failed=failed[ix],
            feet=geo.feet(st)[0] - e.origins[ix, None, :],
            load=e.loads[ix].amax(1),
            upright=st[1][:, 2, 2],
            **reasons,
        )
        logs.append(row)
    src = {k: torch.stack([x[k] for x in logs]) for k in logs[0]}
    first = src["failed"].int().argmax(0).cpu().numpy() + 1
    print("baseline", first, d.steps.iloc[ix].tolist(), flush=True)
    assert min(first) > max(STARTS)
    np.savez_compressed(
        out / "source.npz", **{k: v.cpu().numpy() for k, v in src.items()}
    )
    return src


def lateral(joints, n, device, wide=False):
    base = offsets(joints, n, device).reshape(32, 6, n, 29)
    amplitudes = base.new_tensor(
        [0.24, -0.24, 0.32, -0.32, 0.40, -0.40]
        if wide
        else [0.04, -0.04, 0.08, -0.08, 0.16, -0.16]
    )
    phase = torch.arange(1, 33, device=device).clamp_max(13)
    envelope = torch.sin(phase * torch.pi / 13).clamp_min(0)
    extra = torch.zeros_like(base)
    for name, sign in [("hip", 1), ("ankle", -1)]:
        extra[..., joints.names.index(f"right_{name}_roll_joint")] = (
            sign * 4 * envelope[:, None, None] * amplitudes[None, :, None]
        )
    return torch.cat([base[:, :5], extra, base[:, 5:]], 1).reshape(32, 12 * n, 29)


def collect(cp, actor, wm, src, out, *, expanded=False, wide=False):
    starts = np.arange(195 if wide else 165, 216, 5) if expanded else STARTS
    count = 12 if expanded else 6
    at = np.repeat(starts, 8)
    trial = np.tile(np.arange(8), len(starts))
    n = len(at)
    m = count * n
    e, geo, sensor = environment(cp, 9, m, 2910, True)
    e.tile.fill_(3)
    e.origins.copy_(torch.as_tensor(e.atlas.origins[3], device=e.device).expand(m, -1))

    def grab(key, delta=0):
        x = src[key][at + delta, trial]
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
    pulse = (
        lateral(e.joints, n, e.device, wide)
        if expanded
        else offsets(e.joints, n, e.device)
    )
    pred = predict(sensor, e, geo, actor, wm, history, scan, pulse)
    torch.testing.assert_close(
        pred["wm_target"][0, :n], grab("target")[:n], atol=2e-5, rtol=0
    )
    print("forecast checked", flush=True)
    limit = torch.as_tensor(np.tile(1050 - at, count), device=e.device)
    live = torch.ones_like(limit, dtype=torch.bool)
    logs = []
    probe = []
    for j in range(int(limit.max())):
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
        st = unpack(nxt)
        reasons = {}
        e.feedback_reward.termination(st, soft=False, reasons=reasons)
        contact = e.foot_forces[:, -1].norm(dim=-1) > 1
        reward, _ = e.feedback_reward.score(
            st, cmd, contact.float(), target, prev, e.foot_forces.mean(1)
        )
        if expanded and j < 65:
            probe.append(
                torch.cat(
                    [
                        geo.feet(st)[0][:, 1] - e.origins,
                        e.loads[:, :, 1].amax(1)[:, None],
                    ],
                    1,
                )
            )
        logs.append(
            dict(
                live=live.clone(),
                reward=reward,
                failed=failed,
                passed=e.passed,
                exited=e.exited,
                x=nxt[:, 0] - e.origins[:, 0],
                **reasons,
            )
        )
        live &= ~(done | failed | (limit <= j + 1))
        if not live.any():
            break
    data = {k: torch.stack([x[k] for x in logs]).cpu().numpy() for k in logs[0]}
    data.update(
        {
            k: v.cpu().numpy()
            for k, v in pred.items()
            if k.endswith(("_failed", "_reward"))
        }
    )
    if probe:
        data["right"] = torch.stack(probe).cpu().numpy()
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite trace")
    np.savez_compressed(out / "forks.npz", at=at, trial=trial, **data)
    print("steps", len(logs), flush=True)


@torch.no_grad()
def run(path, source, out, expanded=False, wide=False):
    expanded = expanded or wide
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    if expanded:
        with np.load(source / "source.npz") as z:
            src = {k: torch.as_tensor(z[k], device="cuda") for k in z.files}
    else:
        src = capture(cp, actor, source, out)
    collect(cp, actor, wm, src, out, expanded=expanded, wide=wide)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("path", "source", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--wide", action="store_true")
    run(**vars(p.parse_args()))
