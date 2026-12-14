"""Matched physical and imagined actions. Freeze policy/critic and cross WM encoding with gap."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from research_a.models.rollout import heading, unpack
from research_a.online.collector import Collector, proprioception
from research_a.online.course_reward import touchdown_event
from research_a.online.dynamics import dynamics_step, new_model, update
from research_a.online.env import FlatG1
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.low_step import StepActor
from research_a.online.normalization import RunningNorm
from research_a.online.optimization import tgi_optimizers
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    course_specs,
)
from research_a.online.wm_terrain import fit_terrain, load_world

H = 32


def critic_for(cp):
    single = cp["config"].get("tgi_recipe", False)
    w, h = (512, 256) if single else (256, 128)
    net = nn.Sequential(
        *([RunningNorm(189)] if single else []),
        nn.Linear(189, w),
        nn.ELU(),
        nn.Linear(w, h),
        nn.ELU(),
        nn.Linear(h, 1),
    )
    net.load_state_dict(cp["critic"])
    return net.cuda().eval().requires_grad_(False)


def setup(cp, split, rows, n, seed):
    cfg = cp["config"]
    atlas = TerrainCourse(course_specs(split, rows))
    # Fixed straight courses for diagnostics, independent of adaptive curriculum.
    env = TerrainG1(n, dict(cfg, tgi_recipe=False), atlas, max_steps=500, seed=seed)
    geo = CourseGeometry(env.model, env.device, env.surface)
    geo.reward = env.feedback_reward
    actor = StepActor(cfg).cuda().eval()
    actor.load_state_dict(cp["ema"])
    sensor = GpuCourseDepth(
        atlas,
        n,
        env.device,
        actor_batch=n,
        query_layout="tgi",
        fpm_online=True,
        fpm_weights=cp["fpm"],
        command=geo.command,
        mark_unknown=cfg.get("scan_source") == "pstm",
        cache_frames=32,
    )
    sensor.fpm_active.fill_(cp["fpm_round"] > cp["run"].get("fpm_bootstrap", 1500))
    collector = Collector(env, actor, seed=seed, course=geo, depth=sensor)
    # Start on the approach. Find the first discontinuity on the physical
    # lane, leaving 0.35–0.90 m of flat space for a natural swing.
    axis = torch.arange(0.8, 3.6, 0.02, device=env.device)
    xy = env.qpos[:, None, :2].expand(-1, len(axis), -1).clone()
    xy[..., 0] = env.origins[:, 0, None] + axis
    h, _ = env.surface.query(xy)
    abrupt = h.diff(dim=1).abs() > 0.045
    edge = torch.where(abrupt.any(1), axis[abrupt.long().argmax(1)], 2.0)
    env.qpos[:, 0] = (
        env.origins[:, 0] + edge - 0.35 - torch.rand(n, device=env.device) * 0.55
    )
    env.qpos[:, 1] += (torch.rand(n, device=env.device) - 0.5) * 0.26
    return env, geo, collector


def configure(geo, env, config):
    # Cache the immutable validation lattice across arms.
    if not hasattr(geo, "wm_map") or "g1" not in (
        config["wm_encoding"],
        config["wm_contact"],
    ):
        geo.configure_world(config, env.atlas)
    else:
        geo.wm_encoding, geo.wm_contact = config["wm_encoding"], config["wm_contact"]
        geo.contact_offset = geo.site_offset if geo.wm_contact == "g1" else geo.bottom


def anchor_batch(c, n, seed):
    r = c.replay
    data = r.data
    # Only current swing state and past observations select anchors.
    t, e = (data["contact"][: r.count].sum(-1) == 1).nonzero(as_tuple=True)
    state = data["state"][t, e]
    local = state[:, 0] - c.env.origins[e, 0]
    keep = (data["step"][t, e] >= 12) & (local > 0.72) & (local < 5.8)
    # Offline diagnostic sampling only. Prefer support boundaries within
    # the next stride, never pass this privileged signal to the Actor.
    xy = state[:, None, :2] + state.new_tensor(
        [[x, y] for x in (-0.08, 0.08, 0.2, 0.32, 0.44) for y in (-0.12, 0.0, 0.12)]
    )
    heights, _ = c.env.surface.query(xy)
    keep &= heights.amax(1) - heights.amin(1) > 0.045
    t, e = t[keep], e[keep]
    gen = torch.Generator(device=t.device).manual_seed(seed)
    perm = torch.randperm(len(t), device=t.device, generator=gen)
    if not len(perm):
        raise RuntimeError("No eligible swing anchors")
    take = perm[torch.arange(n // 2, device=t.device) % len(perm)].repeat_interleave(2)
    return r.read(t[take], e[take], starts_only=True)


class NativePhysics:
    """Independent deterministic MuJoCo states for small finite differences."""

    def __init__(self, env):
        self.env = env
        self.rows = [mujoco.MjData(env.model) for _ in range(env.num_envs)]
        self.start = int(env.model.sensor("left_ground_force").adr[0])

    def reset(self, raw):
        for data, x in zip(self.rows, raw.cpu().numpy(), strict=True):
            mujoco.mj_resetData(self.env.model, data)
            data.qpos[:] = x[:36]
            data.qvel[:] = x[36:]

    def step(self, targets):
        controls = self.env.joints.controls(targets).cpu().numpy()
        forces = np.empty(tuple(self.env.foot_forces.shape), dtype=np.float32)
        state = np.empty((len(self.rows), 71), dtype=np.float32)
        for i, (data, u) in enumerate(zip(self.rows, controls, strict=True)):
            data.ctrl[:] = u
            for t in range(forces.shape[1]):
                mujoco.mj_step(self.env.model, data)
                forces[i, t] = -data.sensordata[self.start : self.start + 6].reshape(
                    2, 3
                )
            state[i, :36] = data.qpos
            state[i, 36:] = data.qvel
        self.env.foot_forces.copy_(torch.from_numpy(forces))
        return torch.from_numpy(state).to(targets.device)


def reset(env, batch):
    raw = batch["state"][:, 0]
    if hasattr(env, "native"):
        env.native.reset(raw)
        return
    FlatG1.reset(env)
    env.qpos.copy_(raw[:, :36])
    env.qvel.copy_(raw[:, 36:])
    env.ctrl.copy_(env.joints.controls(batch["previous"][:, 0]))


def support(geo, state):
    # Independent physical label from exact top faces, not the learned model or reward grid.
    foot, orient = geo.feet(state)
    points = geo.sole_points(foot, orient)
    height, safe = geo.terrain.walkable(points[..., :2])
    # Compare the ground under the footprint to its highest support. A heel
    # lifted on level ground must not turn an otherwise flat landing into an edge.
    top = height.masked_fill(~safe, -torch.inf).amax(-1, keepdim=True)
    supported = safe & ((height - top).abs() < 0.03)
    return supported.float().mean(-1)


def rollout(
    env,
    geo,
    c,
    critic,
    batch,
    *,
    wm=None,
    actions=None,
    offset=None,
    swap=False,
    truth=False,
    diagnostics=False,
):
    physical = wm is None
    closed = actions is None
    if physical:
        reset(env, batch)
    state = unpack(batch["state"][:, 0])
    previous = batch["previous"][:, 0]
    cmd = batch["command"][:, 0]
    before = batch["contact"][:, 0].float()
    history, mask = batch["history"], batch["history_mask"]
    if closed:
        branch = c.depth.branch(c.replay, batch)
    records = []
    for t in range(H):
        if closed:
            details = {}
            scan = branch(state, cmd, details=details)
            if truth:
                # Same centers, camera pose and clipping, replacing only height readings.
                original = c.depth.truth_map
                try:
                    c.depth.truth_map = geo.reward
                    scan = c.depth.features(state, None, cmd)[0]
                finally:
                    c.depth.truth_map = original
            if swap and t == 0:
                scan = scan.clone().reshape(-1, 2, 51)
                scan[1::2, :, 2:] = scan[1::2, :, 2:].flip(-1)
                scan = scan.flatten(1)
            a = c.actor.transform(c.actor.mean(history, mask, cmd, scan))
            if offset is not None:
                a = a + offset[:, t]
        else:
            a = actions[:, t]
        a = a.clamp(-10, 10)
        target = env.joints.targets(a)
        if physical:
            raw = (
                env.native.step(target)
                if hasattr(env, "native")
                else FlatG1.step(env, a)[0]
            )
            following = unpack(raw)
            contact = (env.foot_forces[:, -1].norm(dim=-1) > 1.0).float()
            force = env.foot_forces.mean(1)
        else:
            following, pred, force = dynamics_step(
                wm, geo, state, target, previous, with_force=True
            )
            contact = pred[:, 70:72].sigmoid()
        reward, missing = geo.reward.score(
            following, cmd, contact, target, previous, force
        )
        soft = 1 - geo.reward.termination(following, soft=True)
        done = geo.reward.termination(following, soft=False)
        event = touchdown_event(before, contact, missing)
        value = critic(geo.reward.critic_features(following, contact, cmd)).squeeze(-1)
        foot = geo.feet(following)[0]
        with torch.no_grad():
            fraction = support(geo, following)
        records.append(
            dict(
                action=a,
                reward=reward,
                soft=soft,
                done=done,
                event=event,
                value=value,
                foot=foot,
                contact=contact,
                force=force,
                support=fraction,
                pos=following[0],
                knee=following[2][:, [3, 9]],
            )
        )
        if diagnostics:
            with torch.no_grad():
                _, orient = geo.feet(following)
                xy = (
                    foot[..., None, :2]
                    + geo.reward.grid @ heading(orient)[..., :2, :2].mT
                )
                records[-1].update(
                    reward_cells=(xy / 0.04).round().int(),
                    saturated=(a.abs() >= 10)
                    | (target == env.joints.lower)
                    | (target == env.joints.upper),
                )
                if geo.wm_contact == "g1":
                    from research_a.models.rollout import mv

                    site = foot + mv(orient, geo.site_offset - geo.bottom)
                    h = geo.wm_map.patch(site, orient, geo.wm_map.sole)
                    records[-1].update(
                        tied=(h == h.amax(-1, keepdim=True)).sum(-1) > 1,
                        highest=h.argmax(-1),
                    )
                if closed:
                    records[-1].update(
                        cells=details["cells"].int(), known=details["z"].isfinite()
                    )
        if closed:
            if physical:
                frame = proprioception(raw, env.joints.default, target)
            else:
                from research_a.online.policy import frame as make_frame

                frame = make_frame(following, env.joints.default, target)
            history = torch.cat((history[:, 1:], frame[:, None]), 1)
            mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
        state, previous, before = following, target, contact
    return {k: torch.stack([r[k] for r in records], 1) for k in records[0]}


def scores(trace, *, hard=False):
    alive = (~trace["done"]).float() if hard else trace["soft"]
    discount = (0.99 * alive).cumprod(1)
    weight = torch.cat((torch.ones_like(discount[:, :1]), discount[:, :-1]), 1)
    plain = (trace["reward"] * weight).cumsum(1)
    value = plain + discount * trace["value"]
    first = (
        torch.where(trace["event"], torch.arange(H, device=alive.device), H)
        .cummin(1)
        .values
    )
    event = value.gather(1, torch.minimum(first, torch.arange(H, device=alive.device)))
    return dict(plain=plain, value=value, event=event)


def landing(trace, batch):
    swing = (~batch["contact"][:, 0].bool()).long().argmax(1)
    row = torch.arange(len(swing), device=swing.device)
    down = (trace["contact"][row, :, swing] > 0.5) & (
        trace["force"][row, :, swing, 2].abs() > 10.0
    )
    first = down.long().argmax(1)
    valid = down.any(1) & ~trace["done"].long().cummax(1).values[row, first].bool()
    return dict(
        valid=valid,
        t=first + 1,
        support=trace["support"][row, first, swing],
        xy=trace["foot"][row, first, swing, :2],
    )


def pair(x):
    return x[::2] - x[1::2]


def average(x):
    return float(x.float().mean()) if x.numel() else None


def compare(real, pred, batch):
    actual = scores(real, hard=True)["plain"]
    baseline = pair(actual)
    predicted = scores(pred)
    a, b = landing(real, batch), landing(pred, batch)
    safe = a["valid"] & (a["support"] >= 0.93)
    edge = a["valid"] & (a["support"] <= 0.8)
    opposite = (safe[::2] & edge[1::2]) | (edge[::2] & safe[1::2])
    delta = baseline[:, -1]
    good = opposite & (delta * pair(safe.float()) > 1e-5)
    report = dict(
        pairs=len(delta),
        landed=int(a["valid"].sum()),
        solid_edge=int(opposite.sum()),
        solid_wins=int(good.sum()),
        ties=int((delta.abs() <= 1e-5).sum()),
        worse_or_tied=int((opposite & ~good).sum()),
        steps={},
    )
    both = a["valid"] & b["valid"]
    report.update(
        matched_landings=int(both.sum()),
        missed=int((a["valid"] & ~b["valid"]).sum()),
        landing_mae_steps=average((a["t"] - b["t"]).abs()[both]),
    )
    for t in (1, 4, 8, 32):
        i = t - 1
        alive = ~real["done"][:, :i].any(1)
        report["steps"][t] = dict(
            rows=int(alive.sum()),
            foot_error_m=average(
                (real["foot"][:, i] - pred["foot"][:, i]).norm(dim=-1)[alive]
            ),
            base_error_m=average(
                (real["pos"][:, i] - pred["pos"][:, i]).norm(dim=-1)[alive]
            ),
            force_error_n=average(
                (real["force"][:, i] - pred["force"][:, i]).norm(dim=-1)[alive]
            ),
            contact_error=average(
                ((real["contact"][:, i] > 0.5) != (pred["contact"][:, i] > 0.5))[alive]
            ),
        )
    for name, score in predicted.items():
        d = pair(score)
        wrong = (d * baseline < 0) & (d.abs() > 1e-5) & (baseline.abs() > 1e-5)
        first = torch.where(wrong, torch.arange(1, H + 1, device=d.device), H + 1).amin(
            1
        )
        report[name] = dict(
            all_reversed=int(wrong[:, -1].sum()),
            tie=int((d[:, -1].abs() <= 1e-5).sum()),
            solid_wins_reversed=int((wrong[:, -1] & good).sum()),
            first_flip_histogram=first[good].bincount(minlength=H + 2).tolist(),
        )
    stages = [pair(predicted[k])[:, -1] for k in ("plain", "value", "event")]
    signs = torch.stack(stages, 1) * delta.sign()[:, None]
    first = torch.where(signs < -1e-5, torch.arange(3, device=delta.device), 3).amin(1)
    report["first_reversal_wm_value_event_none"] = (
        first[good].bincount(minlength=4).tolist()
    )
    report["stable_forward_solid_wins"] = int(
        (
            good
            & (
                (
                    (real["pos"][:, -1, 0] > batch["state"][:, 0, 0] + 0.05)
                    & ~real["done"].any(1)
                    & safe
                )
                .reshape(-1, 2)
                .any(1)
            )
        ).sum()
    )
    return report


def save(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=192)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=108)
    args = parser.parse_args()
    if args.envs % 2 or not 40 <= args.steps <= 200:
        parser.error("Use an even environment count and 40–200 steps")
    torch.manual_seed(args.seed)
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        seed=args.seed,
        envs=args.envs,
        steps=args.steps,
        updates=args.updates,
        batch=args.batch,
        checkpoint=args.checkpoint.name,
        sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        train_rows=[0, 4, 8],
        validation_rows=[2, 6],
        arms={},
    )
    train, tg, tc = setup(cp, "train", report["train_rows"], args.envs, args.seed)
    tc.collect(args.steps, update_norm=False)
    env, geo, c = setup(
        cp, "validation", report["validation_rows"], args.envs, args.seed + 1
    )
    c.collect(args.steps, update_norm=False)
    critic = critic_for(cp)
    batch = anchor_batch(c, args.envs, args.seed + 2)
    offset = torch.zeros(args.envs, H, 29, device=env.device)
    pulse = torch.randn(args.envs // 2, 1, 12, device=env.device) * 0.45
    offset[::2, :8, :12] = pulse
    offset[1::2, :8, :12] = -pulse
    with torch.no_grad():
        real = rollout(env, geo, c, critic, batch, offset=offset)
        swapped = rollout(env, geo, c, critic, batch, swap=True)
        a = landing(swapped, batch)
        valid = a["valid"][::2] & a["valid"][1::2]
        report["swap"] = dict(
            paired_landings=int(valid.sum()),
            action_delta_rad=average(
                pair(swapped["action"][:, 0]).square().mean(1).sqrt() * 0.25
            ),
            landing_delta_m=average(pair(a["xy"]).norm(dim=-1)[valid]),
        )
    report["unique_anchors"] = len(
        torch.unique(batch["start"] * args.envs + batch["env"])
    )
    # Persist causal poses only for repeatable gradient and visibility audits.
    depth = c.depth
    prefix = {
        k: getattr(depth, k)
        for k in ("ticks", "episodes", "position_at", "rotation_at")
    }
    meta = {k: c.replay.data[k] for k in ("episode", "step")}
    torch.save(
        dict(batch=batch, real=real, swapped=swapped, prefix=prefix, meta=meta),
        args.output / "pairs.pt",
    )
    for encoding, contact in (
        ("legacy", "legacy"),
        ("g1", "legacy"),
        ("legacy", "g1"),
        ("g1", "g1"),
    ):
        name = f"{encoding}-{contact}"
        cfg = dict(cp["config"], wm_encoding=encoding, wm_contact=contact)
        configure(tg, train, cfg)
        configure(geo, env, cfg)
        model = new_model(env.device, cfg)
        load_world(model, cfg, cp, reset_terrain=True)
        rng = torch.Generator(device=env.device).manual_seed(args.seed + 3)

        def sample(rng=rng):
            return tc.replay.sample(args.batch, generator=rng)

        fit_terrain(model, tg, sample())
        opts = tgi_optimizers(model, "world", 2e-4)
        for _ in range(args.updates):
            losses = update(model, tg, opts, sample())
        model.eval().requires_grad_(False)
        with torch.no_grad():
            pred = rollout(env, geo, c, critic, batch, wm=model, actions=real["action"])
            report["arms"][name] = compare(real, pred, batch)
            report["arms"][name]["last_update"] = losses.tolist()
        torch.save(
            dict(model=model.state_dict(), config=cfg, pred=pred),
            args.output / (name + ".pt"),
        )
        save(args.output / "report.json", report)
        print(name, report["arms"][name]["solid_wins"], flush=True)


if __name__ == "__main__":
    main()
