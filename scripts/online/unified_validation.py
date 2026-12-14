"""Independent deterministic course checks and paired physical probes for group C."""

import gc
import json
from statistics import mean

import torch
from audit_replay_gait import touchdowns
from evaluate_flat_pilot import flat_outcomes
from probe_flat_exploration import setup

from research_a.models.rollout import unpack
from research_a.online.continuous_course import scaled_spec
from research_a.online.dynamics import dynamics_step
from research_a.online.footholds import foothold_input, future_footholds
from research_a.online.terrain_course import FINISH, TerrainCourse, stage_specs
from research_a.online.unified_course import HORIZONS
from research_a.terrains.geometry import KINDS


def fpm_check(c, first):
    d = c.replay.data
    raw = d["next_state"]
    feet = torch.cat(
        [c.course.feet(unpack(block.flatten(0, 1)))[0] for block in raw.split(32)]
    ).reshape(*raw.shape[:2], 2, 3)
    rotations = unpack(raw.flatten(0, 1))[1].reshape(*raw.shape[:2], 3, 3)
    labels, valid = future_footholds(
        d["fpm_contact"], d["fallen"] | d["timeout"], raw[..., :3], rotations, feet
    )
    t, w = (valid[:-1] & first[1:]).nonzero(as_tuple=True)
    worlds = len(w.unique())
    if not worlds:
        return {"worlds": 0, "error_m": None, "nominal_m": None}
    prediction = c.depth.predictor(
        foothold_input(unpack(d["state"][t + 1, w]), d["command"][t + 1, w])
    )

    def error(x):
        distances = (x - labels[t, w]).norm(dim=-1).mean(-1)
        # Equal weight per independent initial state.
        return float(
            (
                torch.zeros_like(first[0], dtype=distances.dtype).scatter_add_(
                    0, w, distances
                )
                / w.bincount(minlength=len(first[0])).clamp_min(1)
            ).sum()
            / worlds
        )

    return {
        "worlds": worlds,
        "error_m": error(prediction),
        "nominal_m": error(c.depth.nominal),
    }


def first_change(sequence, initial):
    changes = sequence != initial
    tick = changes.long().argmax(0) + 1
    return torch.where(changes.any(0), tick, len(sequence) + 1)


def paired_probe(c, model, first, seed, level):
    """Copy one live state per selected world into twins and test two open-loop actions.

    The probe uses an evaluation-only simulator and never appends to training replay.
    Opposite perturbations of equal size prevent reward ranking by noise magnitude alone.
    """
    env, geo, d = c.env, c.course, c.replay.data
    half = env.num_envs // 2
    rng = torch.Generator(device=env.device).manual_seed(seed + 90000)
    size = max(HORIZONS)
    eligible = first[size - 1 :].clone()
    if level:
        # Require a state inside the obstacles, not the flat launch strip.
        x = d["state"][: len(eligible), :, 0]
        eligible &= (x >= 2.0) & (x <= 7.0)
    worlds = eligible.any(0).nonzero().flatten()[:half]
    if len(worlds) < 32:
        return {}
    n = len(worlds)
    worlds = worlds.repeat((half + n - 1) // n)[:half]
    u = torch.rand(eligible.shape, device=env.device, generator=rng)
    ticks = u.masked_fill(~eligible, -1).argmax(0)[worlds]

    def both(x):
        return torch.cat((x, x), dim=0)

    initial = both(d["state"][ticks, worlds])
    previous = both(d["previous"][ticks, worlds])
    command = both(d["command"][ticks, worlds])
    contact = both(d["contact"][ticks, worlds])
    env.reset()
    env.qpos.copy_(initial[:, :36])
    env.qvel.copy_(initial[:, 36:])
    env.ctrl.copy_(env.joints.controls(previous))
    predicted = unpack(initial)
    start_feet = geo.feet(predicted)[0]
    active = torch.ones_like(env.steps, dtype=torch.bool)
    truth = previous.new_zeros(len(previous))
    imagined = torch.zeros_like(truth)
    survival = torch.ones_like(truth)
    physical_contact, model_contact = [], []
    result = {}
    for t in range(size):
        a = d["action"][ticks + t, worlds]
        noise = torch.randn(a.shape, device=a.device, generator=rng)
        delta_action = c.actor.imag_noise * noise
        actions = torch.cat((a - delta_action, a + delta_action)).clamp(-10, 10)
        raw, target, failed, terminal = env.step(actions)
        actual = unpack(raw)
        following, pred, force = dynamics_step(
            model, geo, predicted, target, previous, with_force=True
        )
        real_touch = env.foot_forces[:, -1].norm(dim=-1) > 1
        prob = pred[:, 70:72].sigmoid()
        physical_contact.append(real_touch)
        model_contact.append(prob >= 0.5)
        fall = geo.reward.termination(following, soft=True)

        def score(
            before, after, feet, forces, penalty, target=target, previous=previous
        ):
            reward = geo.reward.score(after, command, feet, target, previous, forces)[0]
            return (
                reward
                + 2 * (after[0][:, 0] - before[0][:, 0]).clamp(-0.02, 0.02)
                - penalty
            )

        truth += (
            0.99**t
            * active
            * score(
                unpack(initial),
                actual,
                real_touch.float(),
                env.foot_forces.mean(1),
                failed.float(),
            )
        )
        imagined += 0.99**t * survival * score(predicted, following, prob, force, fall)
        survival *= 1 - fall
        previous, predicted, initial = target, following, raw
        h = t + 1
        if h in HORIZONS:
            delta, estimate = (x[:n] - x[half : half + n] for x in (truth, imagined))
            valid = delta.abs() > 1e-6
            # Rank *all* non-tied pairs, including failures. Kinematics are only
            # comparable for twins still live at the start of this control step.
            matched = valid & active[:n] & active[half : half + n]
            if matched.any() and torch.isfinite(estimate[valid]).all():
                ids = torch.cat((matched, matched.new_zeros(half - n))).repeat(2)
                end = geo.feet(actual)[0]
                feet = geo.feet(following)[0]
                measured = first_change(torch.stack(physical_contact), contact)
                guessed = first_change(torch.stack(model_contact), contact)
                if not torch.isfinite(feet[ids]).all():
                    break
                result[str(h)] = {
                    "pairs": int(valid.sum()),
                    "matched": int(matched.sum()),
                    "accuracy": float(((delta * estimate)[valid] > 0).float().mean()),
                    "foot_m": float((feet - end)[ids].norm(dim=-1).mean()),
                    "hold_foot_m": float((start_feet - end)[ids].norm(dim=-1).mean()),
                    "contact_ticks": float(
                        (guessed - measured)[ids].abs().float().mean()
                    ),
                    "hold_contact_ticks": float((h + 1 - measured)[ids].float().mean()),
                }
        active &= ~(failed | terminal)
        if not active.any():
            break
    return result


def flat_summary(rows):
    return {
        "episodes": len(rows),
        "first_step": sum(r["first_verified_tick"] is not None for r in rows),
        "opposite_step": sum(r["second_verified_tick"] is not None for r in rows),
        "stable_second": sum(r["stable_second_step"] for r in rows),
        "survival": mean(r["survived_5s"] for r in rows),
        "joint_success": mean(
            r["survived_5s"] and r["stable_second_step"] for r in rows
        ),
        "distance_m": mean(r["distance_m"] for r in rows),
        "speed_mae_mps": mean(r["speed_mae_mps"] for r in rows),
        "alternations": mean(r["alternations"] for r in rows),
    }


def stable_pass(d, first, end):
    hits = touchdowns({**d, "fz": d["foot_force"][..., 2]})
    hits &= ~hits.all(-1, keepdim=True) & first[..., None]
    x = d["next_state"][..., 0]
    crossing = first & (x >= FINISH) & ~d["fallen"]
    reached = (x >= end) & first & ~d["fallen"]
    hits &= reached[..., None]
    # Both feet must take load on distinct ticks after leaving the obstacle.
    return float((crossing.any(0) & hits.any(0).all(-1)).float().mean())


@torch.no_grad()
def batch(cp, model, atlas, seed, level, *, ema=True):
    steps = 1050 if level else 250
    c, geo, initial = setup(cp, cp, atlas, seed, 128, ema, amplitude=0.0, steps=steps)
    geo.configure_world(cp["config"], atlas)
    geo.reward = c.env.feedback_reward
    c.collect(steps, update_norm=False)
    d = c.replay.data
    first = d["episode"] == d["episode"][:1]
    result = {"seed": seed, "episodes": 128, "initial_sha256": initial, "level": level}
    if level:
        end = float(atlas.tiles[0][0][1].top[:, 0].min())
        result["stable_pass"] = stable_pass(d, first, end)
    else:
        rows = flat_outcomes(c)
        result.update(flat_summary(rows), outcomes=rows)
        if ema:
            result["fpm"] = fpm_check(c, first)
    if ema:
        result["wm"] = paired_probe(c, model, first, seed, level)
    return result


def validate(policy, fpm, config, run, course, iteration, output, previous):
    cp = {
        "actor": policy.actor.state_dict(),
        "ema": policy.ema.state_dict(),
        "config": config,
        "run": run,
        "fpm": fpm,
        "fpm_round": iteration,
        "fpm_active": course.fpm_ready,
    }
    specs = {
        cfg.kind: (name, cfg)
        for name, cfg in stage_specs(
            "D", "validation", [9], box_layout=config["box_layout"]
        )
    }

    def atlas(kind, level):
        key, cfg = specs[kind]
        return TerrainCourse(
            [(key, scaled_spec(cfg, level))], pit_floor=config["pit_floor"]
        )

    flat, raw, obstacles = [], [], {}
    plane = atlas(KINDS[0], 0)
    seeds = [2609 + 2 * course.evaluations, 2610 + 2 * course.evaluations]
    for seed in seeds:
        flat.append(batch(cp, policy.wm, plane, seed, 0))
        gc.collect()
        raw.append(batch(cp, policy.wm, plane, seed, 0, ema=False))
        if raw[-1]["initial_sha256"] != flat[-1]["initial_sha256"]:
            raise RuntimeError("Actor and EMA initial conditions differ")
        gc.collect()
    if course.unlocked:
        for kind, level in zip(KINDS, course.current.tolist(), strict=True):
            if level:
                terrain = atlas(kind, level)
                obstacles[kind] = []
                for seed in seeds:
                    obstacles[kind].append(batch(cp, policy.wm, terrain, seed, level))
                    gc.collect()
    course.assess(flat, obstacles)
    score = [
        sum(course.current.tolist()) if course.unlocked else 0,
        *[
            mean(b[k] for b in flat)
            for k in (
                "joint_success",
                "opposite_step",
                "first_step",
                "survival",
                "distance_m",
            )
        ],
    ]
    best = previous.get("best", [-1] * len(score))
    # Report a plateau for review after three checks. A single seed or a transient
    # phase change must not silently cancel the planned 5k training budget.
    metrics = score + [-mean(b["speed_mae_mps"] for b in flat)]
    peak = previous.get("peak", [-1.0] * len(metrics))
    improved = [
        x >= y + eps
        for x, y, eps in zip(
            metrics, peak, (1, 0.01, 1, 1, 0.01, 0.10, 0.01), strict=True
        )
    ]
    last = iteration if any(improved) else previous.get("last", iteration)
    progress = {
        "round": iteration,
        "score": score,
        "best": max(best, score),
        "new_best": score > best,
        "best_round": iteration if score > best else previous.get("best_round"),
        "peak": [
            x if ok else y for x, y, ok in zip(metrics, peak, improved, strict=True)
        ],
        "last": last,
        "plateau_review": iteration - max(1500, last) >= 1500,
        "fpm_ready": course.fpm_ready,
        "horizons": course.horizons.tolist(),
        "levels": course.current.tolist(),
        "unlocked": course.unlocked,
        "mixed": course.mixed,
    }
    report = {
        "progress": progress,
        "ema": flat,
        "actor": raw,
        "obstacles": obstacles,
        "evaluated_fpm": cp["fpm_active"],
    }
    (output / f"eval_{iteration}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return progress
