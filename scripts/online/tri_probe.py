"""Frozen G1 probe. Each immutable course drives collision, depth, WM and reward."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.course_depth import EXPOSURE_STEPS
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.gpu_course_depth import GpuCourseDepth, GpuImaginedDepth
from research_a.online.low_step import StepActor
from research_a.online.policy import frame
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from research_a.terrains.geometry import slab

H = 32
PULSES = ("normal", "left+", "left-", "right+", "right-", "sham")
MODES = PULSES + (
    "zero",
    "flat",
    "shuffle",
    "nominal",
    "lag5",
    "lag15",
    "repeat",
    "old_view",
    "replay",
)


def scene(kind, x, h, lateral=0.0):
    # Specify one tile before constructing any derived mesh / raster / index.
    if not (1.5 <= x <= 2.4 and 0.02 <= h <= 0.24 and abs(lateral) <= 0.5):
        raise ValueError("Edit outside the development envelope")
    spec = next(
        s
        for s in stage_specs("D", "validation", [5], box_layout="v2")
        if s[1].kind == kind
    )
    atlas = TerrainCourse([spec], pit_floor=True)
    parts, spawn = atlas.tiles[0]
    if kind == "stairs":
        feature = slab(x, 8.0, 0.0, 8.0, h)
    elif kind == "random_boxes":
        feature = slab(x, x + 0.4, 3.78 + lateral, 4.22 + lateral, h)
    else:
        raise ValueError(kind)
    atlas.tiles[0] = ([slab(0.0, 8.0, 0.0, 8.0), feature, parts[-1]], spawn)
    return atlas


def modify(scan, perm, mode):
    """H-only D8500. Preserve the two coordinates and the exact unknown mask except in zero."""
    out = scan.clone()
    h = out.view(len(scan), 2, 51)[..., 2:]
    if mode == "zero":
        h.zero_()
    elif mode == "flat":
        h.masked_fill_(h != 2.0, 0.0)
    elif mode == "shuffle":
        # Sort only the valid indices by a fixed random key and keep unknowns in place.
        valid = h != 2.0
        order = perm.expand_as(h).masked_fill(~valid, torch.inf).argsort(-1)
        rank = (valid.long().cumsum(-1) - 1).clamp_min(0)
        h.copy_(torch.where(valid, h.gather(-1, order.gather(-1, rank)), h))
    else:
        raise ValueError(mode)
    return out


def offsets(joints, n, device):
    delta = torch.zeros(len(PULSES), 29, device=device)
    for i, key in enumerate(PULSES[1:-1], 1):
        for joint, gain in zip(("hip_pitch", "knee", "ankle_pitch"), (-0.5, 1.0, -0.5)):
            delta[i, joints.names.index(f"{key[:-1]}_{joint}_joint")] = gain * (
                0.16 if key[-1] == "+" else -0.16
            )
    phase = torch.arange(1, H + 1, device=device).clamp_max(13)
    envelope = torch.sin(phase * torch.pi / 13).clamp_min(0)
    return envelope[:, None, None] * delta.repeat_interleave(n, 0)


class Obstacle:
    """First solver contact with the edited solid, including riser collisions."""

    def __init__(self, e):
        self.d = e.sim.wp_data
        self.feature = e.model.geom("course_00_0001").id
        self.first = torch.full_like(e.steps, 10**6)
        self.idx = torch.arange(self.d.contact.pos.shape[0], device=e.device)
        self.steps = e.steps

    def __call__(self, k):
        geom = wp.to_torch(self.d.contact.geom)
        row = wp.to_torch(self.d.contact.worldid).long().clamp(0, len(self.first) - 1)
        hit = (self.idx < wp.to_torch(self.d.nacon)[0]) & (geom == self.feature).any(1)
        self.first.scatter_reduce_(
            0, row, torch.where(hit, self.steps[row] * 10 + k, 10**6), reduce="amin"
        )


def act(actor, history, mask, cmd, scan):
    return actor.transform(actor.mean(history, mask, cmd, scan)).clamp(-10, 10)


def forecast(
    sensor,
    e,
    geo,
    actor,
    wm,
    history,
    scan,
    impulse,
    *,
    observe=None,
    lanes=None,
    plan=None,
):
    """Branch before a pulse. Reuse only past camera slots. Finish before live sensor writes."""
    m = impulse.shape[1]
    ix = slice(None, m) if lanes is None else lanes
    rows = sensor.rows[ix]
    refs = (
        rows[:, None] * sensor.capacity
        + (sensor.sequence[ix, None] - sensor.lag) % sensor.capacity
    )
    stamps = sensor.slot_ticks[refs]
    slots = len(impulse) // EXPOSURE_STEPS + 1
    if m * slots > sensor.branch_shape[0] * sensor.branch_shape[1]:
        raise ValueError("Insufficient depth scratch for forecast")
    scratch = (
        torch.arange(m * slots, dtype=torch.int32, device=e.device).reshape(m, slots)
        + sensor.live_slots
    )
    steps = e.steps[ix].clone()
    depth = GpuImaginedDepth(sensor, refs.int(), stamps, steps, steps, None, scratch)
    st = unpack(e.state()[ix])
    prev = e.joints.from_controls(e.ctrl[ix])
    history = history[ix].clone()
    mask = torch.ones(history.shape[:2], device=e.device, dtype=torch.bool)
    result = []
    for j in range(len(impulse)):
        cmd = geo.command(st)
        features = depth(st, cmd)
        if j == 0:
            # Different GEMM batch sizes can differ by a float32 rounding unit.
            torch.testing.assert_close(
                features,
                scan[ix],
                rtol=0,
                atol=2e-6 if lanes is not None else torch.finfo(torch.float32).eps,
            )
        base = (
            plan[j]
            if plan is not None and j < len(plan)
            else act(actor, history, mask, cmd, features)
        )
        u = (base + impulse[j]).clamp(-10, 10)
        target = e.joints.targets(u)
        st, pred, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
        contact = pred[:, 70:72].sigmoid()
        r, _ = e.feedback_reward.score(st, cmd, contact, target, prev, force)
        if observe is not None:
            observe(st)
        result.append(
            (
                r,
                geo.feet(st)[0],
                contact,
                e.feedback_reward.termination(st, soft=False),
                target,
                st[0],
            )
        )
        history = torch.cat(
            (history[:, 1:], frame(st, e.joints.default, target)[:, None]), 1
        )
        prev = target
    return dict(
        zip(
            ("wm_reward", "wm_feet", "wm_contact", "wm_failed", "wm_target", "wm_pos"),
            (torch.stack(x) for x in zip(*result)),
        )
    )


def event_start(first_substeps, stop):
    """Schedule a layout from separate calibration resets, never from test futures."""
    first = np.asarray(first_substeps)
    ticks = first[first < stop * 10] // 10
    valid = np.arange(80, stop - H + 1)
    if not ticks.size or not valid.size:
        raise ValueError("No schedulable obstacle contact")
    offsets = ticks[None, :] - valid[:, None]
    count = ((offsets >= 6) & (offsets < H - 5)).sum(1)
    if not count.max():
        raise ValueError("No admissible schedule")
    # Tie break by targeting contact in the middle of the window.
    return int(valid[np.lexsort((abs(offsets - 16).mean(1), -count))[0]])


def probe(cp, actor, wm, args, kind, x, h, lateral, ref, fork):
    cfg = cp["config"]
    atlas = scene(kind, x, h, lateral)
    n = args.n
    m = len(PULSES) * n
    count = n * len(MODES)
    stop = args.start + H + args.after
    e = TerrainG1(count, cfg, atlas, max_steps=stop, seed=args.seed)
    # Exact paired initial conditions, varying approach phase across starts.
    e.qpos[:n, 0] += torch.linspace(-0.08, 0.08, n, device=e.device)
    for buf in (e.qpos, e.qvel, e.ctrl):
        buf[:] = buf[:n].repeat(len(MODES), 1)
    obstacle = Obstacle(e)
    e.contact_observer = obstacle
    geo = CourseGeometry(e.model, e.device, e.surface)
    geo.configure_world(cfg, atlas)
    sensor = GpuCourseDepth(
        atlas,
        count + n,
        e.device,
        replay_capacity=0,
        actor_batch=m,
        horizon=H,
        representation="H",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(True)
    old = GpuCourseDepth(
        scene("stairs", 1.95, 0.12),
        n,
        e.device,
        replay_capacity=0,
        representation="H",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        mark_unknown=True,
    )
    old.fpm_active.fill_(True)
    history = e.qpos.new_zeros(count, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    impulse = offsets(e.joints, n, e.device)
    perm = torch.rand((2, 49), generator=torch.Generator().manual_seed(args.seed)).to(
        e.device
    )
    log = {
        k: []
        for k in (
            "state",
            "scan",
            "target",
            "feet",
            "reward",
            "failed",
            "contact",
            "depth",
            "b_target",
            "b_scan",
            "pos",
            "loads",
        )
    }
    components = {}
    delayed = []
    for tick in range(stop):
        # Warp contact reductions are not bitwise deterministic. Replicate the
        # integration state before every prefix observation, including at fork.
        if tick <= fork:
            for buf in (
                e.qpos,
                e.qvel,
                e.ctrl,
                wp.to_torch(e.sim.wp_data.qacc_warmstart),
            ):
                buf[n:m] = buf[:n].repeat(len(PULSES) - 1, 1)
        raw = e.state()
        st = unpack(raw)
        prev = e.joints.from_controls(e.ctrl)
        cmd = geo.command(st)
        history = torch.cat(
            (history[:, 1:], frame(st, e.joints.default, prev)[:, None]), 1
        )
        mask = e.steps[:, None] >= lag
        # B layer: replay the reference camera path, never inject it into a physical arm.
        ghost = raw[:n] if ref is None else ref["state"][tick]
        both = torch.cat((raw, ghost))
        scan = sensor.observe(
            both, e.steps[:1].expand(count + n), e.episode[:1].expand(count + n), tick
        )
        if tick % EXPOSURE_STEPS == 0:
            slot = (
                sensor.rows[-n:] * sensor.capacity
                + sensor.sequence[-n:] % sensor.capacity
            )
            log["depth"].append(wp.to_torch(sensor.surfaces.frames.depth)[slot])
        gh = history[:n] if ref is None else ref["hist"][tick]
        ghost_action = act(actor, gh, mask[:n], geo.command(unpack(ghost)), scan[-n:])
        log["b_target"].append(e.joints.targets(ghost_action))
        log["b_scan"].append(scan[-n:])
        if ref is None:
            log.setdefault("hist", []).append(history[:n])
        scan = scan[:count].clone()
        delayed.append(scan.clone())
        for mode in MODES[len(PULSES) :]:
            i = MODES.index(mode) * n
            ix = slice(i, i + n)
            if mode == "old_view":
                scan[ix] = old.observe(raw[ix], e.steps[ix], e.episode[ix], tick)
            elif mode in ("zero", "flat", "shuffle"):
                scan[ix] = modify(scan[ix], perm, mode)
            elif mode == "nominal":
                sensor.fpm_active.fill_(False)
                recent = sensor.sequence[ix, None] - sensor.lag
                slots = (
                    sensor.rows[ix, None] * sensor.capacity + recent % sensor.capacity
                )
                scan[ix] = sensor.features(
                    unpack(raw[ix]), slots.masked_fill(recent < 0, -1).int()
                )[0]
                sensor.fpm_active.fill_(True)
            elif mode.startswith("lag"):
                scan[ix] = delayed[max(0, tick - int(mode[3:]))][ix]
        u = act(actor, history, mask, cmd, scan)
        if ref is None:
            log.setdefault("original_action", []).append(u[:n].clone())
        else:
            u[-n:] = ref["original_action"][tick]
        j = tick - fork
        if j == 0:
            for item in (raw, history, prev, scan):
                torch.testing.assert_close(
                    item[:m],
                    item[:n].repeat(len(PULSES), *([1] * (item.ndim - 1))),
                    atol=1e-6,
                    rtol=0,
                )
            prediction = forecast(sensor, e, geo, actor, wm, history, scan, impulse)
        if 0 <= j < H:
            u[:m] = (u[:m] + impulse[j]).clamp(-10, 10)
        following, target, failed, _ = e.step(u)
        nxt = unpack(following)
        contact = e.foot_forces[:, -1].norm(dim=-1) > 1.0
        terms = {} if 0 <= j < H else None
        reward, _ = e.feedback_reward.score(
            nxt, cmd, contact.float(), target, prev, e.foot_forces.mean(1), terms=terms
        )
        if terms:
            for key, value in terms.items():
                components.setdefault("real_" + key, []).append(value[:m].clone())
        for k, v in {
            "state": raw[:n],
            "scan": scan,
            "target": target,
            "feet": geo.feet(nxt)[0],
            "reward": reward,
            "failed": failed,
            "contact": contact,
            "pos": nxt[0],
            "loads": e.loads.clone(),
        }.items():
            log[k].append(v)
    out = {k: torch.stack(v) for k, v in log.items()}
    out.update({k: torch.stack(v) for k, v in components.items()})
    out.update(prediction, first=obstacle.first)
    return out


def guided_cases(foot, probability):
    """Choose editing sites from WM-only predicted elevated touchdown events."""
    on = (probability[1:] >= 0.5) & (probability[:-1] < 0.5)
    pos = foot[1:]
    hit = pos[on & (pos[..., 2] > 0.06) & (abs(pos[..., 0] - 1.95) < 0.25)]
    if not len(hit):
        raise ValueError("No elevated touchdown anchor in reference WM rollout")
    x = float(np.round(np.median(hit[:, 0]) - 0.07, 3))
    # Put a side rim two cm outside the nominal landing lane, or remove it.
    side = float(np.round(0.22 - np.median(np.abs(hit[:, 1] - 4)) - 0.02, 3))
    return {
        "rise": ("stairs", x, 0.14, 0.0),
        "drop": ("stairs", x, 0.10, 0.0),
        "rim_left": ("random_boxes", x, 0.14, side),
        "rim_right": ("random_boxes", x, 0.14, -side),
        "platform": ("random_boxes", x, 0.14, 0.0),
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--start", type=int, default=168)
    p.add_argument("--after", type=int, default=108)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--guided", action="store_true")
    group.add_argument(
        "--schedule-from",
        type=Path,
        help="Previous geometry and contact times, independent reset seed required",
    )
    args = p.parse_args()
    if args.n < 1 or args.start < 80 or args.after < 0:
        p.error("Need full sensor history, positive batch and nonnegative follow-up")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = cp["config"]
    if (
        cfg["scan_source"] != "pstm"
        or cfg["representation"] != "H"
        or not cp["fpm_active"]
    ):
        raise ValueError("Expected active D8500 H-only online FPM/PSTM")
    actor = StepActor(cfg).float().cuda().eval()
    actor.load_state_dict(cp["ema"])
    wm = new_model("cuda", cfg).eval()
    wm.load_state_dict(cp["model"])
    cases = {
        "base": ("stairs", 1.95, 0.12, 0.0),
        "high": ("stairs", 1.95, 0.16, 0.0),
        "low": ("stairs", 1.95, 0.08, 0.0),
        "early": ("stairs", 1.90, 0.12, 0.0),
        "late": ("stairs", 2.0, 0.12, 0.0),
        "block": ("random_boxes", 1.95, 0.12, 0.0),
        "shift": ("random_boxes", 1.95, 0.12, 0.10),
    }
    if args.guided:
        cases = {"base": cases["base"]}
    if args.smoke:
        cases = {k: cases[k] for k in ("base", "high")}
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    forks = {}
    if args.schedule_from:
        old = json.loads((args.schedule_from / "protocol.json").read_text())
        if old["seed"] == args.seed or old["sha256"] != digest:
            raise ValueError("Schedule requires a separate seed and same weights")
        cases = old["cases"]
        for k in cases:
            with np.load(args.schedule_from / f"{k}.npz") as data:
                forks[k] = event_start(
                    data["first"][: old["n"]], args.start + H + args.after
                )
    meta = {
        "forks": forks,
        "schedule_seed": old["seed"] if args.schedule_from else None,
        "n": args.n,
        "seed": args.seed,
        "start": args.start,
        "horizon": H,
        "after": args.after,
        "modes": MODES,
        "cases": cases,
        "sha256": digest,
        "round": cp["round"],
    }
    (args.out / "protocol.json").write_text(json.dumps(meta, indent=2))
    ref = None
    queue = list(cases.items())
    for name, params in queue:
        out = probe(cp, actor, wm, args, *params, ref, forks.get(name, args.start))
        if ref is not None:
            torch.testing.assert_close(out["state"][0], ref["state"][0], rtol=0, atol=0)
        if args.guided and name == "base":
            additions = guided_cases(
                out["wm_feet"][:, : args.n].cpu().numpy(),
                out["wm_contact"][:, : args.n].cpu().numpy(),
            )
            cases.update(additions)
            queue.extend(additions.items())
            meta["guided"] = True
            (args.out / "protocol.json").write_text(json.dumps(meta, indent=2))
        if ref is None:
            ref = {k: out[k] for k in ("state", "hist", "original_action")}
        print(
            name,
            out["first"][: args.n].tolist(),
            out["pos"][-1, : args.n, 0].tolist(),
            flush=True,
        )
        np.savez_compressed(
            args.out / f"{name}.npz",
            **{k: v.cpu().numpy() for k, v in out.items() if k != "hist"},
        )
        del out


if __name__ == "__main__":
    main()
