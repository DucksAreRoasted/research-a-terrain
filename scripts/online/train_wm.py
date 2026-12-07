"""Headless online flat G1 warm-up with a fixed randomly initialized behavior."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import torch
import warp as wp
from torch.utils.tensorboard import SummaryWriter

from research_a.models.rollout import unpack
from research_a.online.collector import PROFILES, ColdActor, Collector
from research_a.online.dynamics import (
    FlatGeometry,
    calibrate,
    new_model,
    objective,
    optimizers,
    update,
)
from research_a.online.env import FlatG1
from research_a.online.policy import Policy, check_value
from research_a.paths import RESULTS


@torch.no_grad()
def evaluate(model, geo, batch):
    loss, mse, bce, out, final = objective(model, geo, batch)
    truth = unpack(batch["state"][:, -1])
    pred = out[:, :, 70:] >= 0
    contact = batch["next_contact"]
    onset = ~batch["contact"] & contact
    hit = pred & ~batch["contact"]

    def distance(a, b):
        return (a - b).norm(dim=-1).mean().item()

    metrics = {
        "loss": loss.item(),
        "delta_mse": mse.item(),
        "contact_bce": bce.item(),
        "pelvis_m": distance(final[0], truth[0]),
        "foot_m": distance(geo.feet(final)[0], geo.feet(truth)[0]),
        "joint_rmse": (final[2] - truth[2]).square().mean().sqrt().item(),
        "velocity_m_s": distance(final[3], truth[3]),
        "contact_accuracy": (pred == contact).float().mean().item(),
        "onset_labels": onset.sum().item(),
        "onset_f1": (
            2 * (hit & onset).sum() / (hit.sum() + onset.sum()).clamp_min(1)
        ).item(),
    }
    if not all(torch.isfinite(torch.tensor(list(metrics.values())))):
        raise FloatingPointError("Invalid validation result")
    return metrics


def reference_batches(actor, seed):
    env = FlatG1(128, foot_sensors=True)
    batches = []
    for offset in (10, 20):
        env.reset()
        c = Collector(env, actor, seed=seed + offset)
        c.collect(100)
        rng = torch.Generator(device=env.device).manual_seed(seed + offset + 1)
        batches.append(c.replay.sample(1024, generator=rng))
    return batches


def sim_tensors(c):
    e = c.env
    return {
        "qpos": e.qpos,
        "qvel": e.qvel,
        "ctrl": e.ctrl,
        "time": e.time,
        "steps": e.steps,
        "episode": e.episode,
        "warmstart": wp.to_torch(e.sim.wp_data.qacc_warmstart),
        "history": c.history,
        "command": c.command,
        "active": c.active,
    }


def save(path, config, iteration, c, model, opts, rng, updates, stats, policy, valid):
    r = c.replay
    length = min(r.count, r.capacity)
    snapshot = {
        "config": config,
        "iteration": iteration,
        "updates": updates,
        "stats": stats,
        "policy": policy.state_dict() if policy else None,
        "critic_calibration_steps": policy.calibration_steps if policy else 0,
        "validation": valid,
        "model": model.state_dict(),
        "actor": c.actor.state_dict(),
        "optimizers": [o.state_dict() for o in opts],
        "sim": sim_tensors(c),
        "count": r.count,
        "generation": r.generation,
        "replay": {
            k: v[:length].clone() if length < r.capacity else v
            for k, v in r.data.items()
        },
        "action_rng": c.generator.get_state(),
        "sample_rng": rng.get_state(),
        "cpu_rng": torch.get_rng_state(),
        "gpu_rng": torch.cuda.get_rng_state(),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(snapshot, tmp)
    tmp.replace(path)


def restore(path, config, c, model, opts, rng, policy, valid):
    s = torch.load(path, map_location="cpu", weights_only=True)
    if s["config"] != config:
        raise ValueError("Checkpoint configuration mismatch")
    if s.get("policy") and not policy:
        raise ValueError("Use --policy for a joint checkpoint")
    if s.get("policy"):
        policy.load_state_dict(s["policy"])
        policy.calibration_steps = s.get("critic_calibration_steps", 0)
    if "validation" in s:
        valid.update({k: v.to(c.env.device) for k, v in s["validation"].items()})
    model.load_state_dict(s["model"])
    c.actor.load_state_dict(s["actor"])
    for o, state in zip(opts, s["optimizers"], strict=True):
        o.load_state_dict(state)
    for k, v in sim_tensors(c).items():
        v.copy_(s["sim"][k])
    r = c.replay
    r.count = s["count"]
    r.generation.copy_(s["generation"])
    for k, v in s["replay"].items():
        r.data[k] = torch.empty(
            (r.capacity, *v.shape[1:]), dtype=v.dtype, device=r.device
        )
        r.data[k][: len(v)].copy_(v)
    c.generator.set_state(s["action_rng"])
    rng.set_state(s["sample_rng"])
    torch.set_rng_state(s["cpu_rng"])
    torch.cuda.set_rng_state(s["gpu_rng"])
    return s["iteration"], s["updates"], s["stats"].to(r.device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--seed", type=int, default=108)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--policy",
        action="store_true",
        help="Enable 8-step flat policy updates after 300 warm-up rounds",
    )
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument(
        "--policy-horizon",
        type=int,
        choices=(8, 16, 32),
        help="Imagined steps per policy rollout, inherited on resume",
    )
    p.add_argument(
        "--balance-weight",
        type=float,
        help="Actor terminal drift penalty, inherited on resume",
    )
    p.add_argument(
        "--paired-weight",
        type=float,
        help="Pair stop and forward imaginations with common noise, inherited on resume",
    )
    p.add_argument(
        "--absolute-pair",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Constrain absolute speeds in paired rollouts, inherited on resume",
    )
    args = p.parse_args()
    if args.policy_horizon and not args.policy:
        p.error("--policy-horizon requires --policy")
    if args.absolute_pair and not args.policy:
        p.error("--absolute-pair requires --policy")
    for weight in (args.balance_weight, args.paired_weight):
        if weight is not None and (
            not args.policy or not math.isfinite(weight) or weight < 0
        ):
            p.error("Actor penalties require --policy and finite nonnegative weights")
    if args.rounds < 2 or args.save_every < 1:
        p.error("Need at least two rounds and a positive save interval")
    n, batch = PROFILES[args.profile]
    config = {
        "version": 1,
        "profile": args.profile,
        "envs": n,
        "batch": batch,
        "seed": args.seed,
        "horizon": 8,
        "lr": 2e-4,
        "capacity": 200,
        "steps": 5,
        "wm_per_round": 4,
    }
    folder = RESULTS / "m0_4" / args.run
    folder.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    torch.manual_seed(args.seed)
    actor = ColdActor().cuda().eval().requires_grad_(False)
    train, valid = reference_batches(actor, args.seed)
    env = FlatG1(n, foot_sensors=True)
    c = Collector(env, actor, seed=args.seed + 1)
    geo = FlatGeometry(env.model, env.device)
    model = new_model(env.device)
    opts = optimizers(model, config["lr"])
    rng = torch.Generator(device=env.device).manual_seed(args.seed + 2)
    iteration = updates = 0
    stats = env.steps.new_zeros(4)
    policy = Policy(actor, env.joints) if args.policy else None
    if args.resume:
        iteration, updates, stats = restore(
            args.resume, config, c, model, opts, rng, policy, valid
        )
        if iteration >= args.rounds:
            p.error("Target must be later than the checkpoint")
    else:
        calibrate(model, geo, train)
    if args.balance_weight is not None:
        policy.balance_weight = args.balance_weight
    if args.paired_weight is not None:
        policy.paired_weight = args.paired_weight
    if policy is not None:
        if args.policy_horizon:
            policy.horizon = args.policy_horizon
        if args.absolute_pair and not policy.paired_weight:
            p.error("--absolute-pair requires a positive paired weight")
        if args.absolute_pair is not None:
            policy.absolute_pair = args.absolute_pair
        if not policy.paired_weight:
            policy.absolute_pair = False
    del train
    with (
        SummaryWriter(str(folder)) as writer,
        (folder / "metrics.jsonl").open("x") as log,
    ):

        def record(row):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    writer.add_scalar(k, v, iteration)

        record(
            {
                "config": config,
                "commit": commit,
                "gpu": torch.cuda.get_device_name(),
                "torch_version": str(torch.__version__),
                "start": iteration,
                "policy_horizon": policy.horizon if policy else None,
                "balance_weight": policy.balance_weight if policy else 0.0,
                "paired_weight": policy.paired_weight if policy else 0.0,
                "absolute_pair": policy.absolute_pair if policy else False,
                "initial": evaluate(model, geo, valid),
            }
        )
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        while iteration < args.rounds:
            active = policy is not None and iteration >= 300
            if active:
                c.command[1::2, 0] = 0.2
            stats += c.collect(policy_version=policy.updates if active else 0)
            iteration += 1
            values = []
            for _ in range(4):
                b = c.replay.sample(batch, generator=rng)
                if b is None:
                    if iteration > 1:
                        raise RuntimeError("No valid training windows")
                    break
                values.append(update(model, geo, opts, b))
                updates += 1
            row = {
                "iteration": iteration,
                "wm_updates": updates,
                "skipped": 4 * iteration - updates,
                "actor_updates": 0,
                "critic_updates": 0,
                "fpm_updates": 0,
                "transitions": c.replay.count * n,
                "falls": stats[0].item(),
            }
            saving = iteration % args.save_every == 0 or iteration == args.rounds
            if active:
                monitor = check_value(
                    policy.critic, c.replay, args.seed + iteration, monitor=True
                )
                policy.bootstrap = monitor["bootstrap"]
                row.update(monitor)
                starts = c.replay.sample(batch, generator=rng, starts_only=True)
                command = c.command[starts["env"]]
                row.update(policy.update(model, geo, starts, command, c.replay))
                row.update(
                    actor_updates=policy.updates,
                    critic_updates=4 * policy.updates + policy.calibration_steps,
                )
                if saving:
                    # Audit the updated critic with the same seed as check_value.py.
                    audit = check_value(policy.critic, c.replay, 1621, monitor=True)
                    policy.bootstrap = audit["bootstrap"]
                    row.update({"checkpoint/" + k: v for k, v in audit.items()})
            if values:
                row.update(
                    zip(
                        ("loss", "delta_mse", "contact_bce", "grad_norm"),
                        torch.stack(values).mean(0).tolist(),
                    )
                )
                row["last_start"] = b["start"][0].item()
                row["last_env"] = b["env"][0].item()
            if iteration % 25 == 0 or iteration == args.rounds:
                metrics = evaluate(model, geo, valid)
                row.update({"val/" + k: v for k, v in metrics.items()})
                row["seconds"] = time.monotonic() - begin
                row["torch_peak_bytes"] = torch.cuda.max_memory_allocated()
                print(json.dumps(row), flush=True)
            record(row)
            if saving:
                save(
                    folder / "latest.pt",
                    config,
                    iteration,
                    c,
                    model,
                    opts,
                    rng,
                    updates,
                    stats,
                    policy,
                    valid,
                )
                writer.flush()


if __name__ == "__main__":
    main()
