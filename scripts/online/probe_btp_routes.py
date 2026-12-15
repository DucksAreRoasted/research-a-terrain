"""Paired, frozen-policy path tracking and BTP branch ablation on validation maps."""

import argparse
from pathlib import Path

import numpy as np
import torch
import train_terrain_wm as t
from evaluate_btp import load_policy

from research_a.online.continuous_course import scaled_spec

DT = 0.02
N = 1050
ROUTES = (
    "straight",
    "s_mild",
    "s_sharp",
    "turns",
    "sidestep",
    "diagonal",
    "stop_go",
    "fast_s",
)


def references(rolling=False):
    """World velocities, yaw reference and body motion command feedforward."""
    time = np.arange(N) * DT
    out = []
    for i, name in enumerate(ROUTES):
        vx = np.full(N, 0.45)
        vy = np.zeros(N)
        if name in ("s_mild", "s_sharp", "fast_s"):
            period = 6 if name == "s_mild" else 4.5
            if name == "fast_s":
                vx[:] = 0.60
            vy = (0.13 if name == "s_mild" else 0.24) * np.sin(
                2 * np.pi * time / period
            )
        if name == "turns":
            angle = 0.75 * np.tanh(2 * np.sin(time * np.pi / 4))
            vx, vy = 0.48 * np.cos(angle), 0.48 * np.sin(angle)
        if name == "sidestep":
            for start, sign in [(5, 1), (11, -1)]:
                mask = (time >= start) & (time < start + 1.5)
                vx[mask], vy[mask] = 0, sign * 0.27
        if name == "diagonal":
            vy[:] = 0.14
        if name == "stop_go":
            vx[(time >= 3) & (time < 6)] = 0.63
            vx[(time >= 6) & (time < 7.5)] = 0
            vx[(time >= 7.5) & (time < 10)] = 0.30
            vx[(time >= 10) & (time < 13)] = 0.60
        yaw = np.zeros(N) if name in ("sidestep", "diagonal") else np.arctan2(vy, vx)
        if rolling:
            # The first two seconds establish a straight gait. Smooth the turn
            # onset over one second, retaining the nominal speed after the ramp.
            blend = 0.5 - 0.5 * np.cos(np.pi * np.clip(time - 2, 0, 1))
            yaw *= blend
            vx = 0.45 + (vx - 0.45) * blend
            vy *= blend
        xy = np.column_stack((vx, vy))
        pos = (xy.cumsum(0) - xy) * DT
        out.append(np.column_stack((pos, yaw, xy, np.gradient(yaw, DT))))
    return np.stack(out, axis=1)


@torch.no_grad()
def run(folder, arm, level, repeats, rolling=False, record=False):
    file = (
        "results/D1213-109/run" if arm == "D" else "results/btp/warm15/run"
    ) + "/weights_8500.pt"
    cp = torch.load(file, map_location="cpu", weights_only=True)
    cfg = cp["config"]
    if arm == "D":
        actor = t.StepActor(cfg).cuda().eval()
        actor.load_state_dict(cp["ema"])
        body = None
    else:
        actor, body = load_policy(cp, "cuda")
    specs = list(t.stage_specs(None, "validation", [level], box_layout="v2"))
    if level == 0:
        specs = [(k, scaled_spec(c, 0)) for k, c in specs]
    atlas = t.TerrainCourse(specs, pit_floor=cfg["pit_floor"])
    n = len(specs) * len(ROUTES) * 2 * repeats
    e = t.TerrainG1(n, cfg, atlas, max_steps=N, seed=111)
    geo = t.CourseGeometry(e.model, e.device, e.surface)
    sensor = t.GpuCourseDepth(
        atlas,
        n,
        e.device,
        replay_capacity=0,
        representation="H",
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        btp=body,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(True)
    idx = np.arange(n)
    routes = (idx // 6) % len(ROUTES)
    signs = 1 - 2 * ((idx // (6 * len(ROUTES))) % 2)
    refs = references(rolling)[:, routes]
    refs[:, :, [1, 2, 4, 5]] *= signs[None, :, None]
    ref = torch.as_tensor(refs, device=e.device, dtype=torch.float32)
    # Pair the velocity jitter across routes, signs and flat/terrain controls.
    width = 6 * len(ROUTES) * 2
    e.qvel[:, :2] = e.qvel[(idx // width) * width + idx % 6, :2].clone()
    init = e.state().clone()
    history = init.new_zeros(n, t.HISTORY, t.FRAME)
    lag = torch.arange(t.HISTORY - 1, -1, -1, device=e.device)
    contact = torch.zeros(n, 2, device=e.device, dtype=torch.bool)
    active = torch.ones(n, device=e.device, dtype=torch.bool)
    log = []
    frames = []
    for tick in range(N):
        raw = e.state()
        if record:
            frames.append(raw[:, :36].clone())
        state = t.unpack(raw)
        r = state[1]
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        c, s = yaw.cos(), yaw.sin()
        x, y, h, vx, vy, w = ref[tick].unbind(1)
        dx, dy = (raw[:, :2] - init[:, :2]).unbind(1)
        err = torch.atan2((h - yaw).sin(), (h - yaw).cos())
        ux = vx + (0.65 * (x - dx)).clamp(-0.12, 0.12)
        uy = vy + (0.85 * (y - dy)).clamp(-0.20, 0.20)
        cmd = torch.stack(
            (
                (c * ux + s * uy).clamp(-0.2, 0.75),
                (-s * ux + c * uy).clamp(-0.35, 0.35),
                (w + 1.3 * err).clamp(-1.0, 1.0),
            ),
            1,
        )
        cmd = torch.where(((vx == 0) & (vy == 0))[:, None], 0.0, cmd)
        history = torch.cat(
            (
                history[:, 1:],
                t.proprioception(raw, e.joints.default, e.joints.from_controls(e.ctrl))[
                    :, None
                ],
            ),
            1,
        )
        mask = e.steps[:, None] >= lag
        terrain = sensor.observe(raw, e.steps, e.episode, tick, command=cmd)
        if arm == "plane":
            # Reconstruct a horizontal plane from the nearest visible token.
            # Keep the state, predicted trajectory, visibility and both FPM grids.
            tokens = terrain[:, actor.scan_width :].reshape(n, 5, 15)
            valid = tokens[:, :, 10:15].bool()
            heights = tokens[:, :, 5:10]
            dz = 5 * tokens[:, :, 3:4]
            nearest = valid.any(-1).long().argmax(1)
            first = (heights - dz).masked_fill(~valid, torch.nan)[
                torch.arange(n, device=e.device), nearest
            ]
            plane = first.nanmedian(-1).values.nan_to_num()
            heights.copy_(
                torch.where(valid, (plane[:, None, None] + dz).clamp(-4, 4), 0.0)
            )
        mean = actor.mean(history, mask, cmd, terrain)
        pred = mean.new_zeros(n, 5, 3)
        diff = mean.new_zeros(n)
        if body is not None:
            base = actor.predict(
                actor.encode(history, mask, cmd, terrain[:, : actor.scan_width])
            )
            diff = (mean - base).square().mean(1).sqrt()
            pred = terrain[:, actor.scan_width :].reshape(n, 5, 15)[:, :, [1, 2, 4]]
            if arm == "off":
                mean = base
        following, _target, failed, terminal = e.step(
            actor.transform(mean).clamp(-10, 10)
        )
        struck = torch.zeros_like(contact)
        for load in e.loads.unbind(1):
            now = torch.where(contact, load > 10, load >= 35)
            struck |= ~contact & now
            contact = now
        sole = geo.support_fraction(t.unpack(following))
        data = torch.stack(
            (
                active,
                e.passed,
                e.fallen,
                e.exited,
                dx,
                dy,
                yaw,
                err,
                diff,
                raw[:, 36],
                raw[:, 37],
            ),
            1,
        )
        log.append(torch.cat((data, struck, sole, cmd, pred.flatten(1), mean), 1))
        active &= ~(failed | terminal)
        if tick % 100 == 0:
            print(tick, int(active.sum()), flush=True)
        # Park completed worlds so a long roll cannot drive them off the atlas.
        e.qpos.copy_(torch.where(active[:, None], e.qpos, init[:, :36]))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
        if not active.any():
            break
    dest = folder / f"{arm}_{level}.npz"
    np.savez(
        dest,
        rolling=rolling,
        data=torch.stack(log).cpu().numpy(),
        initial=init.cpu().numpy(),
        ref=refs[: len(log)].astype("f"),
        routes=routes,
        signs=signs,
        kind=np.array([c.kind for _, c in specs])[idx % 6],
        edge=np.array(
            [np.random.default_rng(c.seed).uniform(1.85, 2.0) for _, c in specs]
        )[idx % 6],
    )
    if record:
        q = torch.stack(frames)
        q[:, :, :3] -= e.origins
        np.save(folder / f"{arm}_{level}_q.npy", q.cpu().numpy())
    print(dest, len(log), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("arm", choices=["D", "B", "off", "plane"])
    p.add_argument("level", type=int, choices=[0, 1, 5, 9])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--rolling", action="store_true")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    torch.manual_seed(111)
    torch.set_float32_matmul_precision("highest")
    a.folder.mkdir(parents=True, exist_ok=True)
    run(a.folder, a.arm, a.level, a.repeats, a.rolling, a.record)
