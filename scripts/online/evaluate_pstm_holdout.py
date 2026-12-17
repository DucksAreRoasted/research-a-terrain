"""Natural validation, no stratified starts. Keep paired rows for uncertainty estimates."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.low_step import StepActor
from research_a.online.transfer_holdout import blind_specs, manifest
from research_a.online.transfer import migrate_e6
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)


def holdout_sensor(cp, env, geo, *, truth=False, nominal=False, force_fpm=False, actor_batch=0):
    cfg = cp["config"]
    sensor = GpuCourseDepth(
        env.atlas,
        env.num_envs,
        env.device,
        replay_capacity=0,
        actor_batch=actor_batch,
        representation=cfg.get("representation", "H"), m9=cfg.get("m9", False),
        preview_layout=cfg.get("preview_layout", "legacy"), m9_version=cfg.get("m9_version", 1),
        forward_stride=cfg.get("forward_stride", 1),
        query_layout="tgi",
        fpm_online=True,
        fpm_weights=cp["fpm"],
        command=geo.command,
        truth_map=env.feedback_reward if truth else None,
        mark_unknown=not truth,
    )
    active = cp.get("fpm_active", cp["fpm_round"] > cp["run"]["fpm_bootstrap"])
    sensor.fpm_active.fill_(force_fpm or (not nominal and active))
    return sensor


@torch.no_grad()
def evaluate(cp, rows, repeats, seed, steps, *, blind_set=False, nominal=False, force_fpm=False, flatten_heights=False, stage=None, truth=False, actor_key="ema", trajectory=None, specs=None, audit=None, stop_tick=None, action_override=None, record_transition=None, scan_transform=None, sensor_noise_seed=None):
    cfg = cp["config"]
    if specs is None:
        specs = blind_specs() if blind_set else stage_specs(
            stage, "validation", rows, box_layout=cfg.get("box_layout", "v1"),
            hard_course=cfg.get("hard_course", False),
        )
    atlas = TerrainCourse(specs, pit_floor=cfg["pit_floor"])
    n = len(atlas.tiles) * repeats
    env = TerrainG1(n, cfg, atlas, max_steps=steps, seed=seed)
    geo = CourseGeometry(env.model, env.device, env.surface)
    actor = StepActor(cfg).cuda().eval()
    actor.load_state_dict(cp[actor_key])
    sensor = holdout_sensor(cp, env, geo, truth=truth, nominal=nominal, force_fpm=force_fpm)
    if sensor_noise_seed is not None:
        if truth:
            raise ValueError("Noisy depth requires camera observations")
        from research_a.online.sensor_noise import imu
        sensor.enable_noise(n, sensor_noise_seed)
    if audit is not None:
        audit.start(cp, env, geo)
    history = env.qpos.new_zeros(n, 5, 96)
    mask = history.new_zeros(n, 5, dtype=torch.bool)
    live = torch.ones_like(env.steps, dtype=torch.bool)
    previous_contact = mask[:, :2].clone()
    previous_loaded = previous_contact.clone()
    # First stair begins where the initial flat slab ends.
    risers = env.qpos.new_tensor([parts[0].top[:, 0].max() for parts, _ in atlas.tiles])
    riser = risers[env.tile]
    stairs = torch.tensor([cfg.kind == "stairs" for _, cfg in atlas.specs], device=env.device)[env.tile]
    reached = torch.zeros_like(live)
    supported = torch.zeros_like(live)
    peak = env.qpos.new_zeros(n)
    metrics = {}

    def add(name, x):
        if name not in metrics:
            metrics[name] = torch.zeros_like(env.steps, dtype=torch.float32)
        metrics[name] += torch.where(live, x, 0)

    record_loads = trajectory is not None and cp.get("record_regional_loads", False)
    if record_loads:
        from research_a.online.foot_loads import FootLoads
        env.contact_observer = FootLoads(env)
        loads, net, slip = [], [], []
    if trajectory is not None:
        poses = [env.qpos.clone()]
    far = torch.zeros_like(env.steps, dtype=torch.float32)
    stop_x = cp.get("stop_exposure_x")
    updating = torch.ones_like(live)
    stopped = torch.full_like(env.steps, -1)
    if stop_x is not None and stop_tick is not None:
        raise ValueError("Choose a position or a tick for stopping exposures")
    for t in range(steps):
        raw = env.state()
        state = unpack(raw)
        previous = env.joints.from_controls(env.ctrl)
        measured = proprioception(raw, env.joints.default, previous)
        if sensor_noise_seed is not None:
            measured = imu(measured, sensor.imu_rng)
        history = torch.cat((history[:, 1:], measured[:, None]), 1)
        mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
        if stop_x is not None:
            stop = live & updating & (raw[:, 0]-env.origins[:, 0] >= stop_x)
            stopped[stop] = t
            updating &= ~stop
        if stop_tick is not None and t >= stop_tick:
            stopped[live & updating] = t
            updating.fill_(False)
        window = getattr(audit, "window", None)
        details = {} if record_transition is not None or window is not None else None
        scan = sensor.observe(raw, env.steps, env.episode, t, details=details, expose=updating if stop_x is not None or stop_tick is not None else None)
        local = scan[:, :102] if actor.m9 else scan
        blind = (local.reshape(n, 2, -1)[..., 2:51] == 2).all((1, 2))
        cmd = geo.command(state)
        flat = local.clone().view(n, 2, -1)
        heights = flat[..., 2:51]
        visible = heights != 2
        center = (heights * visible).sum(-1, keepdim=True) / visible.sum(-1, keepdim=True).clamp_min(1)
        heights.copy_(torch.where(visible, center, heights))
        if actor.m9:
            ahead, valid = scan[:, 102:162].chunk(2, 1)
            average = (ahead * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
            flat = torch.cat((flat.flatten(1), average * valid, valid, scan[:, 162:]), 1)
        if scan_transform is not None:
            if flatten_heights:
                raise ValueError("Choose a single scan intervention")
            scan = scan_transform(scan)
        if window is not None:
            scan = window.apply(t, scan, details, raw, history[:, -1], cmd,
                                raw[:, 0] - env.origins[:, 0], live)
        factual = actor.mean(history, mask, cmd, scan)
        counter = actor.mean(history, mask, cmd, flat.flatten(1))
        local_x = raw[:, 0] - env.origins[:, 0]
        approach = (local_x >= 1.) & (local_x < 1.55)
        add("approach_steps", approach)
        add("approach_action_delta", approach * (factual-counter).abs().mean(1))
        action = actor.transform(counter if flatten_heights else factual).clamp(-10, 10)
        if action_override is not None:
            action = action_override(t, env, geo, history, mask, cmd, raw, action)
        if audit is not None:
            audit.before_step(t, env, actor, history, mask, cmd, scan, flat.flatten(1), action, raw, live)
        raw, target, failed, terminal = env.step(action)
        if trajectory is not None:
            poses.append(env.qpos.clone())
            if record_loads:
                loads.append(env.contact_observer.output.clone())
                net.append(env.foot_forces[..., 2].clone())
                slip.append(env.contact_observer.slip.clone())
        following = unpack(raw)
        force = env.foot_forces.mean(1)
        contact = env.foot_forces[:, -1].norm(dim=-1) > 1
        loaded = force[..., 2].abs() > 35
        terms = {}
        reward, _ = env.feedback_reward.score(
            following, cmd, contact.float(), target, previous, force, terms=terms
        )
        if record_transition is not None:
            record_transition(env, state, details, following, contact, terms)
        for key, value in terms.items():
            add("reward_" + key, value)
        add("return", reward)
        add("blind_steps", blind)
        add("blind_return", reward * blind)
        add("steps", torch.ones_like(live))
        add("passed", env.passed)
        add("fell", env.fallen)
        add("exited", env.exited)
        reasons = {}
        env.feedback_reward.termination(following, soft=False, reasons=reasons)
        for name, triggered in reasons.items():
            add("fall_" + name, (env.fallen & triggered).float())
        add("knee_sum", (raw[:, [10, 16]] * loaded).sum(1))
        add("loaded", loaded.sum(1))
        x = raw[:, 0] - env.origins[:, 0]
        far = torch.where(live, torch.maximum(x, far), far)
        landed = contact & ~previous_contact & (x > 1.85)[:, None]
        previous_contact = contact
        add("landings", landed.sum(1))
        points = geo.points(following)
        height, _, _, edge = env.feedback_reward.sample(points[..., :2])
        touching_edge = ((edge >= 0.5) & ((points[..., 2] - height).abs() <= 0.035)).any(-1)
        bearing = loaded & ~previous_loaded & (x > 1.85)[:, None]
        previous_loaded = loaded
        sole = geo.support_fraction(following)
        if window is not None:
            window.record(sole, touching_edge, force)
        feet = geo.feet(following)[0]
        if audit is not None:
            audit.after_step(t, feet - env.origins[:, None], bearing & live[:, None])
        rel = feet[..., 0] - env.origins[:, :1] - riser[:, None]
        near = (rel >= -.15) & (rel <= .05) & ~loaded
        peak = torch.where(live & stairs, torch.maximum(peak, torch.where(near, feet[..., 2], 0.).amax(1)), peak)
        reached |= live & stairs & (rel >= 0).any(1)
        supported |= live & stairs & ~failed & (loaded & (rel >= 0) & (sole >= .75)).any(1)
        add("loaded_landings", bearing.sum(1))
        add("supported_landings", (bearing & ~touching_edge & (geo.support_fraction(following) >= .75)).sum(1))
        add("edge_landings", (landed & touching_edge).sum(1))
        add("low_support", (landed & (geo.support_fraction(following) < 0.75)).sum(1))
        add("horizontal_impacts", ((force[..., :2].norm(dim=-1) > 120) & landed).sum(1))
        live &= ~(failed | terminal)
        if not live.any():
            break
        ids = (failed | terminal).nonzero().flatten()
        if len(ids):
            env.reset(ids)
    if trajectory is not None:
        import numpy as np
        qpos = torch.stack(poses)
        qpos[:, :, :3] -= env.origins
        extra = {}
        if record_loads:
            extra["regional_fz"] = torch.stack(loads).cpu().numpy()
            extra["sensor_fz"] = torch.stack(net).cpu().numpy()
            extra["slip_mps"] = torch.stack(slip).cpu().numpy()
        np.savez_compressed(trajectory, qpos=qpos.cpu().numpy(), **extra)
    if stop_x is not None or stop_tick is not None:
        metrics["exposure_stop_tick"] = stopped
    metrics["farthest_m"] = far
    metrics["stair_reached"] = reached
    metrics["stair_supported_beyond"] = supported
    metrics["stair_approach_peak_sole_m"] = peak
    torch.testing.assert_close(
        sum(v for k, v in metrics.items() if k.startswith("reward_")),
        metrics["return"],
        rtol=2e-5,
        atol=2e-4,
    )
    return [
        dict(
            tile=atlas.specs[i % len(atlas.tiles)][0],
            kind=atlas.specs[i % len(atlas.tiles)][1].kind,
            repeat=i // len(atlas.tiles),
            seed=seed,
            **{k: float(v[i]) for k, v in metrics.items()},
        )
        for i in range(n)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seeds", nargs="+", type=int, default=[1209, 1210])
    p.add_argument("--steps", type=int, default=1050)
    p.add_argument("--record-poses", action="store_true")
    p.add_argument("--record-loads", action="store_true", help="Also record poses and regional substep ground forces")
    p.add_argument("--stage", choices=["B", "C", "D"])
    p.add_argument("--box-layout", choices=["v1", "v2"], help="Override stage D validation layout")
    p.add_argument("--truth", action="store_true")
    p.add_argument("--hard-course", action="store_true",
                   help="Evaluate an existing D or M9 checkpoint on M6 geometry")
    p.add_argument("--stop-exposure-x", type=float, help="Stop new frames after crossing this tile-local x in metres")
    p.add_argument("--actor-key", choices=["ema", "actor"], default="ema")
    p.add_argument("--e6", choices=["history", "fold"])
    p.add_argument("--blind-manifest", type=Path)
    center = p.add_mutually_exclusive_group()
    center.add_argument("--nominal", action="store_true")
    center.add_argument("--force-fpm", action="store_true")
    p.add_argument("--flatten-heights", action="store_true")
    args = p.parse_args()
    args.record_poses |= args.record_loads
    if args.e6 and args.actor_key != "ema":
        p.error("E6 migration starts from EMA")
    if args.blind_manifest and args.stage:
        p.error("Blind evaluation has its own geometry")
    if args.blind_manifest:
        locked = json.loads(args.blind_manifest.read_text())
        if locked != json.loads(json.dumps(manifest())):
            p.error("Blind manifest mismatch")
        args.seeds, args.repeats, args.steps = locked["seeds"], locked["repeats"], locked["steps"]
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.hard_course:
        if args.blind_manifest or args.e6 or args.box_layout or args.stage not in (None, "D"):
            p.error("Hard evaluation uses its own stage D geometry")
        cp["config"]["hard_course"] = True
    if args.box_layout:
        if cp["config"].get("hard_course"):
            p.error("Hard geometry has its own box layout")
        if args.stage != "D" or args.e6:
            p.error("--box-layout requires stage D and a terrain checkpoint")
        cp["config"]["box_layout"] = args.box_layout
    if args.e6:
        cfg = dict(cp["config"], tgi_recipe=True, tgi_feedback=True, pit_floor=True,
                   course_fused_actor=True, keep_history=args.e6 == "history")
        actor = StepActor(cfg)
        cp = dict(config=cfg, ema=migrate_e6(cp["policy"]["ema"], actor), fpm=None,
                  fpm_round=0, run=dict(seed=cfg["seed"], fpm_bootstrap=0), round=0)
    if args.force_fpm and cp["fpm"] is None:
        p.error("Forced FPM needs trained predictor weights")
    cp["record_regional_loads"] = args.record_loads
    cp["stop_exposure_x"] = args.stop_exposure_x
    out = dict(
        stop_exposure_x=args.stop_exposure_x, force_fpm=args.force_fpm, e6=args.e6, stage=args.stage, truth=args.truth, actor_key=args.actor_key,
        sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        blind_set=bool(args.blind_manifest), nominal=args.nominal, flatten_heights=args.flatten_heights,
        train_seed=cp["run"]["seed"],
        round=cp["round"],
        config=cp["config"],
        steps=args.steps,
        rows=[],
    )
    for seed in args.seeds:
        torch.manual_seed(seed)
        out["rows"].extend(evaluate(cp, args.rows, args.repeats, seed, args.steps, blind_set=bool(args.blind_manifest), nominal=args.nominal, force_fpm=args.force_fpm, flatten_heights=args.flatten_heights, stage=args.stage, truth=args.truth, actor_key=args.actor_key, trajectory=args.output.with_suffix(f".{seed}.npz") if args.record_poses else None))
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(
            seed,
            sum(row["passed"] for row in out["rows"]),
            len(out["rows"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
