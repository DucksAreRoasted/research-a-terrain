"""P10 replay and re-close D8500 after staged replacements of the joint targets."""

import argparse
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.online.actions import JointTargets
from research_a.online.collector import proprioception
from research_a.online.course_reward import TerrainReward
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.env import flat_model
from research_a.online.gpu_course_depth import GpuCourseDepth, GpuImaginedDepth
from research_a.online.policy import frame
from research_a.online.replay import HISTORY
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, stage_specs
from scripts.online.tri_factor import load
from scripts.online.tri_probe import act, offsets
from scripts.online.tri_value_phase import onset


def schedules(first):
    # First physical loading of the untreated branch. All candidates use the same clock.
    i = np.arange(32)[:, None]
    before = i <= first
    late = i > first + 5
    middle = ~(before | late)
    for k in range(8):
        yield (
            f"mix{k}",
            (before & bool(k & 1)) | (middle & bool(k & 2)) | (late & bool(k & 4)),
            False,
        )
    for k in (8, 16, 24):
        prefix = np.broadcast_to(i < k, before.shape)
        yield f"prefix{k}", prefix, False
        yield f"suffix{k}", ~prefix, False
        yield f"live{k}", prefix, True
    yield "live0", np.zeros_like(before), True
    yield "live_hit", before, True
    yield "live_five", ~late, True


def controls(first, z):
    # Enumerate all other surviving trials at this tick on the same course.
    keep = z["keep"]
    keys = z["ticks"] * 6 + z["lanes"] % 6
    for shift in range(1, 4):
        alt = first.copy()
        for key in np.unique(keys[keep]):
            ids = np.flatnonzero(keep & (keys == key))
            if len(ids) > 4:
                raise ValueError("Expected at most four trials per block")
            if len(ids) > 1:
                alt[ids] = first[np.roll(ids, 1 + (shift - 1) % (len(ids) - 1))]
        yield f"rotate{shift}", np.arange(32)[:, None] <= alt + 5, True
    n = len(first)
    predicted = onset(z["wm_contact"][:, :n] >= 0.5, z["wm_failed"][:, :n], 1)
    yield "predicted", np.arange(32)[:, None] <= predicted + 5, True


def depth_branch(sensor, m):
    rows = sensor.rows[:m]
    refs = (
        rows[:, None] * sensor.capacity
        + (sensor.sequence[:m, None] - sensor.lag) % sensor.capacity
    )
    stamps = sensor.slot_ticks[refs]
    scratch = (
        torch.arange(m * 7, dtype=torch.int32, device=rows.device).reshape(m, 7)
        + sensor.live_slots
    )
    steps = torch.full_like(rows, 75)
    return GpuImaginedDepth(sensor, refs.int(), stamps, steps, steps, None, scratch)


@torch.no_grad()
def setup_fork(cp, root, level):
    cfg = cp["config"]
    model = flat_model()
    device = torch.device("cuda:0")
    joints = JointTargets(model, device, tgi_pose=cfg["tgi_pose"])
    joints.linear_actions = cfg["linear_actions"]
    atlas = TerrainCourse(
        stage_specs("D", "validation", [level], box_layout="v2"),
        pit_floor=cfg["pit_floor"],
    )
    geo = CourseGeometry(model, device, atlas.lookup(device))
    geo.configure_world(cfg, atlas)
    reward = TerrainReward(geo, joints, tgi=True)
    reward.enable_hiking(
        model, atlas, radius=cfg["edge_radius"], weight=cfg["edge_weight"]
    )
    with np.load(root / "branches" / f"row{level}_150.npz") as f:
        z = dict(f)
    n = len(z["keep"])
    m = n * 6
    starts = np.where(z["keep"], z["ticks"], 100)
    sensor = GpuCourseDepth(
        atlas,
        m,
        device,
        replay_capacity=0,
        representation="H",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        mark_unknown=True,
        actor_batch=m,
        horizon=32,
    )
    sensor.fpm_active.fill_(True)
    with np.load(root / "factor" / f"row{level}.npz") as f:
        source = {k: f[k] for k in ("state", "prev", "scan")}

    def grab(k, i=0):
        return torch.as_tensor(source[k][starts + i, z["lanes"]], device=device).repeat(
            6, 1
        )

    hist = torch.stack(
        [
            proprioception(grab("state", j), joints.default, grab("prev", j))
            for j in range(1 - HISTORY, 1)
        ],
        1,
    )
    mask = torch.ones((m, HISTORY), device=device, dtype=torch.bool)
    steps = torch.zeros(m, device=device, dtype=torch.long)
    for j in range(-70, 1, 5):
        scan = sensor.observe(grab("state", j), steps + j + 75, steps, 75 + j)
    torch.testing.assert_close(scan, grab("scan"), rtol=0, atol=2e-6)
    perturb = offsets(joints, n, device)
    return (
        z,
        geo,
        joints,
        reward,
        sensor,
        hist,
        mask,
        perturb,
        grab("state"),
        grab("prev"),
    )


@torch.no_grad()
def run(cp, actor, wm, root, out, level, only_controls=False):
    z, geo, joints, reward, sensor, hist, mask, perturb, start, previous = setup_fork(
        cp, root, level
    )
    device = start.device
    m = len(start)
    n = len(z["keep"])
    first = onset(z["loaded"][:, :n], z["failed"][:, :n], 1)
    actual, original = [
        torch.as_tensor(z[k], device=device) for k in ["target", "wm_target"]
    ]
    arms = list(controls(first, z))
    if not only_controls:
        arms = list(schedules(first)) + arms
    for name, rule, live in arms:
        sel = torch.as_tensor(np.tile(rule, (1, 6)), device=device)
        st = unpack(start)
        prev = previous
        history = hist
        if live:
            depth = depth_branch(sensor, m)
        rows = []
        for j in range(32):
            cmd = geo.command(st)
            if live:
                scan = depth(st, cmd)
                action = (act(actor, history, mask, cmd, scan) + perturb[j]).clamp(
                    -10, 10
                )
                raw = joints.targets(action)
            else:
                raw = original[j]
            target = torch.where(sel[j, :, None], actual[j], raw)
            st, pred, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
            prob = pred[:, 70:72].sigmoid()
            terms = {}
            score, _ = reward.score(st, cmd, prob, target, prev, force, terms=terms)
            rows.append(
                {
                    "reward": score,
                    "feet": geo.feet(st)[0],
                    "contact": prob,
                    "failed": reward.termination(st, soft=False),
                    "target_rms": (target - actual[j]).square().mean(1).sqrt(),
                    **{
                        k: terms[k]
                        for k in [
                            "support",
                            "hiking_edge",
                            "slip",
                            "action_change",
                            "impact",
                        ]
                    },
                }
            )
            if live:
                history = torch.cat(
                    [history[:, 1:], frame(st, joints.default, target)[:, None]], 1
                )
            prev = target
        data = {k: torch.stack([a[k] for a in rows]).cpu().numpy() for k in rows[0]}
        if not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError("Invalid rollout")
        if name in ("mix0", "live0"):
            for key in ("reward", "feet", "contact", "failed"):
                np.testing.assert_allclose(
                    data[key],
                    z["wm_" + key],
                    atol=2e-5,
                    rtol=0,
                    err_msg=name + " " + key,
                )
        np.savez_compressed(out / f"{level}_{name}.npz", **data)
        print(level, name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    p.add_argument("--only-controls", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cp, actor = load(args.path)
    wm = new_model("cuda:0", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for level in args.rows:
        run(cp, actor, wm, args.root, args.out, level, args.only_controls)
