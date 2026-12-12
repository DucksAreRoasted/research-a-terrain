"""Compare prospectively scored policy perturbations from identical flat physics states."""

import argparse
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from audit_replay_gait import touchdowns
from evaluate_pstm_holdout import holdout_sensor
from probe_flat_exploration import setup
from summarize_transfer import checkpoint_sha256
from train_terrain_wm import BFloatMLP, Imagination, imagined_step

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.continuous_course import scaled_spec
from research_a.online.course_reward import touchdown_event
from research_a.online.dynamics import new_model
from research_a.online.policy import flat_returns
from research_a.online.recovery_starts import RecoveryStarts
from research_a.online.terrain_course import TerrainCourse, stage_specs
from research_a.robots.g1 import CONTROL_DT

HORIZON = 32
FOLLOW = 250


def noise_family(seed, count):
    """First half uses collection noise. Second half uses correlated exploration."""
    rng = torch.Generator().manual_seed(seed)
    prefix = torch.randn(HORIZON, count, 29, generator=rng)
    broad = prefix[:, count // 2 :]
    for tick in range(1, HORIZON):
        broad[tick] = 0.9 * broad[tick - 1] + math.sqrt(1 - 0.9**2) * broad[tick]
    prefix[:, : count // 2] *= 0.08
    broad *= 0.40
    tail = 0.08 * torch.randn(FOLLOW - HORIZON, 1, 29, generator=rng)
    return torch.cat((prefix, tail.expand(-1, count, -1)))


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().contiguous().cpu().numpy().tobytes()
    ).hexdigest()


@torch.no_grad()
def predictions(
    cp,
    collector,
    geo,
    noise,
    *,
    trace=None,
    sensor_checkpoint=None,
    bootstrap_details=None,
    fixed_command=False,
    bf16=False,
):
    """The planner receives only the reset state, its initial exposure and candidate noise."""
    env, actor = collector.env, collector.actor
    if bf16:
        actor = copy.deepcopy(actor)
        actor.net = BFloatMLP(*actor.net)
        if actor.adapt is not None:
            actor.adapt = BFloatMLP(*actor.adapt)
    raw = env.state()
    state = unpack(raw)
    previous = env.joints.from_controls(env.ctrl)
    history = collector.history.clone()
    history[:, -1] = proprioception(raw, env.joints.default, previous)
    mask = env.steps[:, None] >= collector.lag
    sensor = holdout_sensor(
        cp if sensor_checkpoint is None else sensor_checkpoint,
        env,
        geo,
        actor_batch=env.num_envs,
    )
    initial_scan = sensor.observe(raw, env.steps, env.episode, 0)
    prefix = SimpleNamespace(
        capacity=1,
        data={
            "step": env.steps[None, :],
            "episode": env.episode[None, :],
            "terrain_observation": initial_scan[None],
        },
    )
    branch = sensor.branch(
        prefix,
        {
            "start": torch.zeros_like(env.steps),
            "env": torch.arange(env.num_envs, device=env.device),
        },
    )
    geo.configure_world(cp["config"], env.atlas)
    geo.reward = env.feedback_reward
    wm = new_model(env.device, cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    if bf16:
        wm.net = BFloatMLP(*wm.net)
    critic = Imagination(
        actor,
        wm,
        geo,
        env.joints,
        SimpleNamespace(**{**cp["run"], "actor_backend": "eager"}),
    ).critic.eval()
    if bf16:
        critic = BFloatMLP(*critic)
    critic.load_state_dict(cp["critic"])
    contact = collector.active.clone()
    total = previous.new_zeros(env.num_envs)
    weight = torch.ones_like(total)
    values, rewards, survivals, events = [], [], [], []
    first_target = None
    initial_command = geo.command(state) if fixed_command else None
    for tick in range(HORIZON):
        cmd = geo.command(state) if initial_command is None else initial_command
        scan = branch(state, cmd)
        output = imagined_step(
            actor,
            critic,
            wm,
            geo,
            env.joints,
            state,
            history,
            mask,
            previous,
            scan,
            noise[tick] / actor.imag_noise,
            contact,
            cmd,
        )
        (
            state,
            previous,
            history,
            mask,
            val,
            _,
            reward,
            live,
            _,
            next_contact,
            missing,
            *_,
        ) = output
        if tick == 0:
            first_target = previous
        total += weight * reward
        weight *= 0.99 * live
        if trace is not None:
            trace.append((total.clone(), weight / (0.99 ** (tick + 1))))
        values.append(val)
        rewards.append(reward)
        survivals.append(live)
        events.append(touchdown_event(contact, next_contact, missing))
        contact = next_contact
    values.append(
        critic(
            geo.reward.critic_features(
                state, contact, initial_command if fixed_command else geo.command(state)
            )
        ).squeeze(-1)
    )
    bootstrap, _ = flat_returns(rewards, survivals, values, events)
    if bootstrap_details is not None:
        hit = torch.stack(events)
        ticks = torch.where(hit.any(0), hit.long().argmax(0) + 1, HORIZON)
        world = torch.arange(env.num_envs, device=env.device)
        discount = 0.99 * torch.stack(survivals)
        weights = torch.cat((torch.ones_like(discount[:1]), discount.cumprod(0)))
        returns = (weights[:-1] * torch.stack(rewards)).cumsum(0)
        prefix = returns[ticks - 1, world]
        tail_weight = weights[ticks, world]
        value = torch.stack(values)[ticks, world]
        torch.testing.assert_close(
            prefix + tail_weight * value, bootstrap, atol=2e-5, rtol=2e-5
        )
        bootstrap_details.update(
            ticks=ticks,
            event=hit.any(0),
            prefix=prefix,
            weight=tail_weight,
            value=value,
            critic=critic,
        )
    return total, bootstrap, first_target


@torch.no_grad()
def physical_return(collector, *, trace=None, horizon=HORIZON, term_trace=None):
    env = collector.env
    d = collector.replay.data
    weight = torch.ones(env.num_envs, device=env.device)
    total = torch.zeros_like(weight)
    components = {}
    for tick in range(horizon):
        state = unpack(d["next_state"][tick])
        contact = d["next_contact"][tick].float()
        parts = {} if term_trace is not None else None
        reward, _ = env.feedback_reward.score(
            state,
            d["command"][tick],
            contact,
            d["target"][tick],
            d["previous"][tick],
            d["foot_force"][tick],
            terms=parts,
        )
        fall = d["fallen"][tick]
        progress = (state[0][:, 0] - d["state"][tick, :, 0]).clamp(-0.02, 0.02)
        total += weight * (reward + 2 * progress - fall.float())
        if parts is not None:
            parts.update(
                directed_progress=2 * progress, early_termination=-fall.float()
            )
            for name, amount in parts.items():
                weighted = weight * amount
                components[name] = components.get(name, 0) + weighted
            if tick + 1 in term_trace:
                torch.testing.assert_close(
                    sum(components.values()), total, atol=5e-5, rtol=1e-5
                )
                term_trace[tick + 1] = components.copy()
        weight *= 0.99 * ~(fall | d["timeout"][tick])
        if trace is not None:
            trace.append((total.clone(), weight > 0))
    return total


@torch.no_grad()
def physics(collector, noise, foot, expected_target):
    env = collector.env
    # Indexed by absolute simulation tick, including in worlds that fall early.
    collector.collect(
        FOLLOW,
        update_norm=False,
        filter_noise=lambda _eps, _steps: (
            noise[collector.replay.count] / collector.actor.action_noise
        ),
    )
    d = collector.replay.data
    torch.testing.assert_close(d["target"][0], expected_target, rtol=1e-5, atol=1e-6)
    total = physical_return(collector)
    first = d["episode"] == d["episode"][:1]
    hits = touchdowns(
        {
            **{k: d[k] for k in ("step", "episode", "fallen", "timeout")},
            "fz": d["foot_force"][..., 2],
        }
    )
    ids = torch.arange(env.num_envs, device=env.device)
    opposite = (hits & ~hits.all(-1, keepdim=True))[:, ids, 1 - foot] & first
    result = {"actual_return": total, "steps": first.sum(0)}
    for end in (50, 100, 250):
        alive = first[end - 1] & ~(d["fallen"][end - 1] | d["timeout"][end - 1])
        dx = d["next_state"][end - 1, :, 0] - d["state"][0, :, 0]
        result[f"alive_{end}"] = alive
        result[f"walk_{end}"] = (
            alive & (dx >= 0.30 * end * CONTROL_DT) & opposite[:end].any(0)
        )
    return result


def concordance(groups, predictor, measured):
    """Give each source state equal weight and predicted ties half credit."""
    agree = []
    for rows in groups:
        p = torch.tensor([r[predictor] for r in rows], dtype=torch.float64)
        a = torch.tensor([r[measured] for r in rows], dtype=torch.float64)
        i, j = torch.triu_indices(len(rows), len(rows), 1)
        observed = (a[i] - a[j]).sign()
        pred = (p[i] - p[j]).sign()
        mask = observed != 0
        if mask.any():
            agree.append(((pred[mask] * observed[mask] + 1) * 0.5).mean().item())
    return mean(agree) if agree else None


def report(groups):
    summary = {}
    for family in ("all", "standard", "correlated"):
        sets = [
            [r for r in group if family == "all" or r["family"] == family]
            for group in groups
        ]
        primary = ("alive_50", "alive_100", "walk_100", "alive_250", "walk_250")
        selections = {}
        for method in ("model_return", "model_bootstrap", "actual_return"):
            chosen = [max(rows, key=lambda x: x[method]) for rows in sets]
            selections[method] = {k: sum(row[k] for row in chosen) for k in primary}
            selections[method]["mean_actual_return"] = mean(
                row["actual_return"] for row in chosen
            )
        summary[family] = {
            "states": len(sets),
            "candidates_per_state": len(sets[0]),
            "mean_actual_return_uniform": mean(
                mean(r["actual_return"] for r in rows) for rows in sets
            ),
            "all_candidates": {
                k: sum(r[k] for rows in sets for r in rows) for k in primary
            },
            "states_with_any": {
                k: sum(any(r[k] for r in rows) for rows in sets) for k in primary
            },
            "expected_states_uniform_choice": {
                k: sum(mean(r[k] for r in rows) for rows in sets) for k in primary
            },
            "selected": selections,
        }
        for predictor in ("model_return", "model_bootstrap"):
            summary[family][predictor + "_within_state_concordance"] = concordance(
                sets, predictor, "actual_return"
            )
    return summary


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--state-batch", type=int, default=4)
    p.add_argument("--noise-seed", type=int, default=5609)
    args = p.parse_args()
    if args.candidates < 4 or args.candidates % 2 or args.state_batch < 1:
        p.error(
            "Use an even candidate count of at least four and a positive state batch"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    cp = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    source = bank["states"]
    n = len(source["world"])
    key, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    test_seed = 4201
    reference, _, _ = setup(cp, cp, atlas, test_seed, n, False)
    initial_xy = reference.env.qpos[:, :2].clone()
    del reference
    groups = []
    receipts = []
    for batch in torch.arange(n).split(args.state_batch):
        sources = batch.repeat_interleave(args.candidates)
        noise = torch.stack(
            [noise_family(args.noise_seed + int(i), args.candidates) for i in batch], 1
        )
        noise = noise.flatten(1, 2).cuda()
        collector, geo, _ = setup(cp, cp, atlas, test_seed, len(sources), False)
        env = collector.env
        worlds = torch.arange(len(sources), device=env.device)
        ids = sources.to(env.device)
        env.qpos[:, :2] = initial_xy[ids]
        starts = RecoveryStarts(bank, env, test_seed)
        starts.place(env, worlds, ids)
        collector.active.copy_(starts.contacts)
        init = torch.cat(
            (env.state(), env.ctrl, collector.active.float()), -1
        ).unflatten(0, (len(batch), args.candidates))
        torch.testing.assert_close(init, init[:, :1].expand_as(init), rtol=0, atol=0)
        # Freeze candidate scores before the first evaluated physical action.
        predicted, bootstrapped, first_target = predictions(cp, collector, geo, noise)
        records = {"model_return": predicted, "model_bootstrap": bootstrapped}
        receipts.append(
            {
                "sources": batch.tolist(),
                "initial_sha256": digest(init[:, 0]),
                "perturbation_sha256": digest(noise[:HORIZON]),
                "model_scores_sha256": digest(torch.stack((predicted, bootstrapped))),
            }
        )
        records.update(
            physics(
                collector, noise, source["foot"][sources].to(env.device), first_target
            )
        )
        if not all(v.isfinite().all() for v in records.values()):
            raise ValueError("Nonfinite candidate measurement")
        rows = [
            {k: v for k, v in zip(records, values, strict=True)}
            for values in zip(
                *(v.cpu().tolist() for v in records.values()), strict=True
            )
        ]
        for j, i in enumerate(batch.tolist()):
            group = rows[j * args.candidates : (j + 1) * args.candidates]
            for k, row in enumerate(group):
                row.update(
                    bank_index=i,
                    source_seed=int(source["seed"][i]),
                    source_world=int(source["world"][i]),
                    candidate=k,
                    family="standard" if k < args.candidates // 2 else "correlated",
                )
            groups.append(group)
        print(f"Scored and simulated {len(groups)}/{n} initial states", flush=True)
    raw = (json.dumps(groups, allow_nan=False) + "\n").encode()
    (args.output / "candidates.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    summary = {
        "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
        "bank_sha256": checkpoint_sha256(args.bank),
        "noise_seed": args.noise_seed,
        "prefix_steps": HORIZON,
        "follow_steps": FOLLOW,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "batches": receipts,
        "results": report(groups),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
