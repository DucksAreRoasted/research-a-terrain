"""Physical five-second flat starts with the collector's policy noise and stored action replay."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from audit_replay_gait import touchdowns
from evaluate_pstm_holdout import holdout_sensor
from summarize_transfer import checkpoint_sha256

from research_a.models.rollout import unpack
from research_a.online.collector import Collector
from research_a.online.continuous_course import scaled_spec
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.low_step import StepActor
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from research_a.robots.g1 import CONTROL_DT


@torch.no_grad()
def setup(
    cp,
    reference,
    atlas,
    seed,
    worlds,
    positive_control,
    *,
    amplitude=None,
    steps=250,
    truth=False,
):
    cfg = dict(cp["config"])
    for key in (
        "tgi_feedback",
        "edge_reward",
        "course_collision",
        "edge_weight",
        "edge_radius",
        "pit_floor",
        "checked_starts",
        "directed_reward",
    ):
        cfg[key] = reference["config"][key]
    env = TerrainG1(worlds, cfg, atlas, max_steps=steps + 1, seed=seed)
    geo = CourseGeometry(env.model, env.device, env.surface)
    actor = StepActor(cp["config"]).to(env.device).eval()
    actor.load_state_dict(cp["ema" if positive_control else "actor"])
    if amplitude is not None:
        actor.action_noise = amplitude
    camera = holdout_sensor(cp, env, geo, truth=truth)
    collector = Collector(
        env, actor, seed=seed + 1, course=geo, depth=camera, capacity=steps
    )
    initial = hashlib.sha256(
        torch.cat((env.state(), env.ctrl), -1).cpu().numpy().tobytes()
    ).hexdigest()
    return collector, geo, initial


@torch.no_grad()
def physical(
    cp,
    reference,
    atlas,
    seed,
    worlds,
    positive_control,
    *,
    amplitude=None,
    filter_noise=None,
    truth=False,
):
    collector, geo, initial = setup(
        cp,
        reference,
        atlas,
        seed,
        worlds,
        positive_control,
        amplitude=amplitude,
        truth=truth,
    )
    env = collector.env
    collector.collect(250, update_norm=False, filter_noise=filter_noise)
    d = collector.replay.data
    first = d["episode"] == d["episode"][:1]
    n = first.sum(0)
    idx = torch.arange(worlds, device=env.device)
    end_x = d["next_state"][n - 1, idx, 0]
    distance = end_x - d["state"][0, :, 0]
    completed = (n == 250) & ~(d["fallen"] | d["timeout"])[n - 1, idx]
    speed_error = (
        ((d["next_state"][:, :, 36] - 0.45).abs() * first).sum(0) + (250 - n) * 0.45
    ) / 250
    h = touchdowns(
        {
            **{k: d[k] for k in ("step", "episode", "fallen", "timeout")},
            "fz": d["foot_force"][..., 2],
        }
    )
    exclusive = h & ~h.all(-1, keepdim=True)
    by_foot = (exclusive & first[..., None]).sum(0)
    any_onset = exclusive.any(-1) & first
    # A complete extra second must fit inside the same, still-live first episode.
    follow = torch.arange(250, device=env.device)[:, None] + 50
    can_follow = (follow < n[None] - 1) | ((follow == n[None] - 1) & completed[None])
    future_x = d["next_state"][:, :, 0][follow.clamp_max(249), idx[None]]
    delta_after = future_x - d["next_state"][:, :, 0]
    follow_ok = any_onset & can_follow
    metrics = {
        "one_second_after_onset": follow_ok.any(0),
        "forward_after_onset": (follow_ok & (delta_after >= 0.30)).any(0),
        "steps": n,
        "survived": completed,
        "distance_m": distance,
        "speed_mae": speed_error,
        "left_onsets": by_foot[:, 0],
        "right_onsets": by_foot[:, 1],
        "passed_all_three": completed & (distance >= 1.5) & (speed_error <= 0.20),
    }
    results = [{k: v[i].item() for k, v in metrics.items()} for i in range(worlds)]
    # Preserve physical successor at termination; suppress subsequent reset episodes in scoring.
    batch = {
        k: d[k][:32].clone()
        for k in (
            "state",
            "next_state",
            "target",
            "previous",
            "command",
            "next_contact",
            "foot_force",
            "fallen",
            "timeout",
        )
    }
    return (
        results,
        batch,
        geo,
        env.feedback_reward,
        initial,
        collector.actor.action_noise,
    )


@torch.no_grad()
def score_on_actions(model, geo, reward, batch, endpoint=None, *, integrate_xy=False):
    s = unpack(batch["state"][0])
    cmd = batch["command"][0]
    w = torch.ones_like(cmd[:, 0])
    total = torch.zeros_like(w)
    curve = {}
    for tick, target in enumerate(batch["target"].unbind(0)):
        if model is None:
            after = unpack(batch["next_state"][tick])
            contact = batch["next_contact"][tick].float()
            forces = batch["foot_force"][tick]
            fall = batch["fallen"][tick].float()
            ended = fall.bool() | batch["timeout"][tick]
        else:
            after, out, forces = dynamics_step(
                model, geo, s, target, batch["previous"][tick], with_force=True
            )
            if integrate_xy:
                xy = s[0][:, :2] + (CONTROL_DT / 2) * (s[3][:, :2] + after[3][:, :2])
                after = (torch.cat((xy, after[0][:, 2:]), -1), *after[1:])
            contact = out[:, 70:72].sigmoid()
            fall = reward.termination(after, soft=True)
            ended = fall
        value, _ = reward.score(
            after, cmd, contact, target, batch["previous"][tick], forces
        )
        total += w * (
            value + 2 * (after[0][:, 0] - s[0][:, 0]).clamp(-0.02, 0.02) - fall
        )
        w *= 0.99 * (1 - ended.float())
        s = after
        if tick + 1 in (8, 16, 32):
            curve[tick + 1] = total.cpu().tolist()
            if endpoint is not None and model is not None:
                truth = unpack(batch["next_state"][tick])
                feet = geo.feet(after)[0]
                feet_true = geo.feet(truth)[0]
                active = ~(batch["fallen"][:tick] | batch["timeout"][:tick]).any(0)
                values = {
                    "root_m": (after[0] - truth[0]).norm(dim=-1),
                    "root_speed_mps": (after[3] - truth[3]).norm(dim=-1),
                    "foot_center_m": (feet - feet_true).norm(dim=-1).mean(-1),
                    "vertical_force_mae_n": (
                        forces[..., 2] - batch["foot_force"][tick, ..., 2]
                    )
                    .abs()
                    .mean(-1),
                }
                endpoint[tick + 1] = {
                    "n": int(active.sum()),
                    **{k: float(v[active].sum()) for k, v in values.items()},
                }
    return curve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("fastd", type=Path)
    p.add_argument("refits", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=[2209, 2210])
    p.add_argument("--refit-names", nargs="*", default=["recent_only", "mixed_early"])
    p.add_argument(
        "--integrate-root-xy",
        action="store_true",
        help="Also score the original model with horizontal pelvis position integrated from its own successive velocities",
    )
    args = p.parse_args()
    if len(set(args.refit_names)) != len(args.refit_names) or set(args.refit_names) & {
        "original",
        "physical",
        "integrated_xy",
    }:
        p.error(
            "Use distinct refit names other than original, physical or integrated_xy"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory")
    sources = {
        "B500": args.checkpoints / "models_500.pt",
        "B3000": args.checkpoints / "models_3000.pt",
        "FastD": args.fastd,
    }
    ref = torch.load(sources["B3000"], map_location="cpu", weights_only=True, mmap=True)
    refits = {key: args.refits / (key + ".pt") for key in args.refit_names}
    spec = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(spec[0], scaled_spec(spec[1], 0))], pit_floor=ref["config"]["pit_floor"]
    )
    models = {}
    for key, path in {"original": None, **refits}.items():
        model = new_model(torch.device("cuda"), ref["config"]).eval()
        model.load_state_dict(
            ref["model"]
            if path is None
            else torch.load(path, map_location="cpu", weights_only=True)
        )
        models[key] = model
    if args.integrate_root_xy:
        models["integrated_xy"] = models["original"]
    raw = {k: [] for k in sources}
    summaries = {}
    initial = {}
    endpoints = {}
    for name, path in sources.items():
        cp = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        for seed in args.seeds:
            torch.manual_seed(seed)
            rows, batch, geo, reward, digest, noise = physical(
                cp, ref, atlas, seed, args.worlds, name == "FastD"
            )
            if initial.setdefault(seed, digest) != digest:
                raise ValueError("Controllers received different initial states")
            geo.configure_world(ref["config"], atlas)
            measured = {key: {} for key in models}
            curves = {
                key: score_on_actions(
                    model,
                    geo,
                    reward,
                    batch,
                    measured.get(key),
                    integrate_xy=key == "integrated_xy",
                )
                for key, model in {"physical": None, **models}.items()
            }
            for key, horizons in measured.items():
                for horizon, values in horizons.items():
                    total = (
                        endpoints.setdefault(name, {})
                        .setdefault(key, {})
                        .setdefault(horizon, {k: 0 for k in values})
                    )
                    for field, value in values.items():
                        total[field] += value
            for i, row in enumerate(rows):
                row.update(
                    seed=seed,
                    world=i,
                    returns={
                        k: {
                            str(h): v[i] if row["steps"] >= h else None
                            for h, v in hs.items()
                        }
                        for k, hs in curves.items()
                    },
                )
            raw[name].extend(rows)
        rows = raw[name]
        summaries[name] = {
            "episodes": len(rows),
            "policy_noise": noise,
            "survived": sum(r["survived"] for r in rows),
            "passed_all_three": sum(r["passed_all_three"] for r in rows),
            "both_feet": sum(
                min(r["left_onsets"], r["right_onsets"]) > 0 for r in rows
            ),
            "mean_displacement_m": sum(r["distance_m"] for r in rows) / len(rows),
            "mean_speed_mae": sum(r["speed_mae"] for r in rows) / len(rows),
        }
        print(name, summaries[name], flush=True)
        (args.output / (name + ".json")).write_text(
            json.dumps(rows, allow_nan=False) + "\n"
        )
    comparisons = {}
    for alt in ("B500", "FastD"):
        curves = {}
        for horizon in ("8", "16", "32"):
            diffs = {}
            valid_pairs = [
                (a, b)
                for a, b in zip(raw[alt], raw["B3000"], strict=True)
                if min(a["steps"], b["steps"]) >= int(horizon)
            ]
            if any(
                (a["seed"], a["world"]) != (b["seed"], b["world"])
                for a, b in valid_pairs
            ):
                raise ValueError("Validation episodes were not paired")
            for key in ("physical", *models):
                diffs[key] = torch.tensor(
                    [
                        a["returns"][key][horizon] - b["returns"][key][horizon]
                        for a, b in valid_pairs
                    ]
                )
            curves[horizon] = {
                k: {
                    "eligible_pairs": len(x),
                    "mean_difference": x.mean().item() if len(x) else None,
                    "higher": int((x > 0).sum()),
                    "strictly_agree_with_physics": int(
                        (x * diffs["physical"] > 0).sum()
                    ),
                }
                for k, x in diffs.items()
            }
        comparisons[alt + "_minus_B3000"] = curves
    for models_for_policy in endpoints.values():
        for estimates in models_for_policy.values():
            for sample in estimates.values():
                for key in sample.keys() - {"n"}:
                    sample[key] = sample[key] / sample["n"] if sample["n"] else None
    result = {
        "integrated_root_xy": args.integrate_root_xy,
        "mean_endpoint_errors": endpoints,
        "physical": summaries,
        "comparisons": comparisons,
        "seeds": args.seeds,
        "initial_sha256": initial,
        "checkpoint_sha256": {
            k: checkpoint_sha256(v) for k, v in {**sources, **refits}.items()
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
