"""Frozen short forks. Rerender the physical prefix, never use recorded FPM scans."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import new_model
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.replay import HISTORY
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from research_a.online.tri import edit
from research_a.online.tri_goals import (
    SwingGoal,
    pitch_residual,
    robust_choice,
    touchdown,
)
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_probe import H, act, forecast

ARMS = (
    "center",
    "near",
    "far",
    "near_control",
    "far_control",
    "near_pulse",
    "far_pulse",
)


def run(cfg, actor, wm, data, row, seed, ticks, sign):
    atlas = TerrainCourse(
        stage_specs("D", "validation", [row], box_layout="v2"), pit_floor=True
    )
    if sign:
        for (_, spec), (parts, _) in zip(atlas.specs, atlas.tiles, strict=True):
            edit(parts, spec.kind, sign)
    size = data["active"].shape[1]
    ix = np.tile(np.arange(size), len(ticks))
    at = np.repeat(ticks, size)
    n = len(ix)
    m = n * len(ARMS)
    e = TerrainG1(m, cfg, atlas, max_steps=1050, seed=seed)
    geo = CourseGeometry(e.model, e.device, e.surface)
    geo.configure_world(cfg, atlas)

    def grab(k, delta=0):
        return torch.as_tensor(data[k][at + delta, ix], device=e.device).repeat(
            len(ARMS), 1
        )

    raw = grab("state")
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(grab("prev")))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    state = unpack(raw)
    motion = e.feedback_reward.foot_motion(state)
    foot = (motion[0][:, :, 2] + 0.04 * motion[2][:, :, 2]).argmax(1)
    lanes = torch.arange(m, device=e.device)
    shift = raw.new_tensor(
        [0, -0.05, 0.05, -0.05, 0.05, -0.05, 0.05]
    ).repeat_interleave(n)
    goals = SwingGoal(state, foot, 0.16 + shift * (lanes < 5 * n))
    sensor = GpuCourseDepth(
        atlas,
        m,
        e.device,
        replay_capacity=0,
        actor_batch=m,
        horizon=H,
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        command=geo.command,
        goal_policy=goals,
        mark_unknown=True,
    )
    assert sensor.predictor is None
    history = torch.stack(
        [
            proprioception(grab("state", k), e.joints.default, grab("prev", k))
            for k in range(1 - HISTORY, 1)
        ],
        1,
    )
    mask = torch.ones(history.shape[:2], device=e.device, dtype=torch.bool)
    for k in range(-70, 1, 5):
        e.steps.fill_(75 + k)
        scan = sensor.observe(grab("state", k), e.steps, e.episode, 75 + k)
    impulse = pitch_residual(e.joints, foot, shift * (lanes >= 3 * n), H)
    pred = forecast(sensor, e, geo, actor, wm, history, scan, impulse)
    logs = []
    for k in range(H):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        if k:
            history = torch.cat(
                (history[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]),
                1,
            )
            scan = sensor.observe(raw, e.steps, e.episode, 75 + k)
        cmd = geo.command(unpack(raw))
        u = (act(actor, history, mask, cmd, scan) + impulse[k]).clamp(-10, 10)
        nxt, target, failed, _ = e.step(u)
        if not k:
            torch.testing.assert_close(target, pred["wm_target"][0], atol=2e-5, rtol=0)
        st = unpack(nxt)
        contact = e.foot_forces[:, -1].norm(dim=-1) > 1
        reward, _ = e.feedback_reward.score(
            st, cmd, contact.float(), target, prev, e.foot_forces.mean(1)
        )
        logs.append(
            (reward, failed, e.loads[lanes, -1, foot], geo.feet(st)[0][lanes, foot, :2])
        )
    rewards, failed, loads, feet = map(torch.stack, zip(*logs))
    first, valid = touchdown(loads, failed)
    xy = feet[first, lanes] - goals.world
    err = (xy[:, None] @ goals.direction).squeeze(1)[:, 0]

    err = err - shift * (lanes >= 5 * n)

    def value(r, f):
        return (r.masked_fill(f.cummax(0).values, 0)).sum(0) - f.any(0).float()

    stats = {
        "error": err,
        "valid": valid,
        "first": first,
        "foot": foot,
        "wm": value(pred["wm_reward"], pred["wm_failed"].bool()),
        "real": value(rewards, failed),
        "fell": failed.any(0),
    }
    if not all(torch.isfinite(v).all() for v in stats.values()):
        raise FloatingPointError("Nonfinite goal probe")
    return {k: v.reshape(len(ARMS), n).cpu() for k, v in stats.items()}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--row", type=int, default=9)
    p.add_argument("--ticks", type=int, nargs="+", default=[140, 150, 160, 170])
    args = p.parse_args()
    meta = json.loads((args.source / "protocol.json").read_text())
    assert meta["sha256"] == SHA and all(t >= 75 and t % 5 == 0 for t in args.ticks)
    cp, actor = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    with np.load(args.source / f"row{args.row}.npz") as f:
        data = {k: f[k] for k in ("state", "prev", "warm", "active")}
    assert data["active"][args.ticks].all()
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for sign in (0, -1, 1):
        z = run(cp["config"], actor, wm, data, args.row, meta["seed"], args.ticks, sign)
        np.savez(args.out / f"edit{sign}.npz", **z)
        results.append(z)
        print(sign, z["valid"].sum(1), flush=True)
    base = results[0]
    summary = {}
    for name, a, b in (("windows", 1, 2), ("control", 3, 4), ("pulse", 5, 6)):
        valid = base["valid"][a] & base["valid"][b]
        delta = base["error"][b] - base["error"][a] + 0.10
        summary[name] = {
            "by_tick_mm": [
                float(d[v].median() * 1000) if v.any() else None
                for d, v in zip(
                    delta.chunk(len(args.ticks)), valid.chunk(len(args.ticks))
                )
            ],
            "n": int(valid.sum()),
            "shift_mm": float(delta[valid].median() * 1000),
            "positive": int((valid & (delta > 0)).sum()),
        }
    ids = [0, 3, 4]
    choice = robust_choice(torch.stack([z["wm"][ids] for z in results]))
    real = base["real"][ids]
    gain = real[choice, torch.arange(len(choice))] - real[0]
    plain = base["wm"][ids].argmax(0)
    plain_gain = real[plain, torch.arange(len(plain))] - real[0]
    summary.update(
        changed=int((choice != plain).sum()),
        original_wm_gain=float(plain_gain.mean()),
        falls=base["fell"].sum(1).tolist(),
        kinds=[
            s.kind
            for _, s in stage_specs("D", "validation", [args.row], box_layout="v2")
        ],
        seed=meta["seed"],
        counts=choice.bincount(minlength=3).tolist(),
        mean_gain=float(gain.mean()),
        arms=ARMS,
        source=SHA,
        row=args.row,
        ticks=args.ticks,
    )
    print(summary)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
