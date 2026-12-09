"""Adapt E6 to the six terrain families with real replay and model imagination."""

import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from research_a.models.rollout import heading, unpack
from research_a.online.collector import Collector, proprioception
from research_a.online.course_depth import CourseDepth
from research_a.online.course_reward import TerrainReward, touchdown_event
from research_a.online.dynamics import dynamics_step, new_model, training_losses, update
from research_a.online.footholds import OnlineFootholdTrainer
from research_a.online.gpu_course_depth import FixedImaginedDepth, GpuCourseDepth
from research_a.online.low_step import StepActor
from research_a.online.normalization import RunningNorm
from research_a.online.optimization import tgi_optimizers
from research_a.online.policy import Mirror, flat_returns, frame, frozen
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import (
    FINISH,
    HALF_WIDTH,
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    course_specs,
)
from research_a.terrains.geometry import KINDS


def course_survival(geo, following):
    p, r, _, velocity, motion, _ = following
    cross_track = geo.terrain.lateral(p[:, 1])
    if getattr(getattr(geo, "reward", None), "tgi", False):
        inside = (25 * (HALF_WIDTH - cross_track.abs())).sigmoid()
        return (1 - geo.reward.termination(following, soft=True)) * inside
    height, supported = geo.terrain.query(p[:, :2])
    clearance = p[:, 2] - torch.where(supported, height, 0)
    survival = (60 * (clearance - 0.43)).sigmoid() * (
        40 * (r[:, 2, 2] - 0.65)
    ).sigmoid()
    inside = (25 * (HALF_WIDTH - cross_track.abs())).sigmoid()
    return survival * inside


def course_reward(geo, state, following, force, target, previous, correction):
    """Legacy course objective for reproducing prior diagnostics."""
    p, r, _, velocity, motion, _ = following
    cross_track = geo.terrain.lateral(p[:, 1])
    survival = course_survival(geo, following)
    speed_error = (velocity[:, :2] - geo.nominal[:2]).square().sum(1)
    progress = (p[:, 0] - state[0][:, 0]).clamp(-0.05, 0.05)
    torso = heading(r)
    impact = (force.norm(dim=-1) - 450).relu().sum(1) / 200
    smooth = (target - previous).square().sum(1)
    score = (
        2 * (-speed_error / 0.25).exp()
        + 10 * progress
        + 0.35 * (r[:, 2, 2] - 0.8)
        - 3 * (1 - torso[:, 0, 0])
        - 0.6 * cross_track.square()
        - 0.1 * (motion[:, 2] - correction[:, 2]).square()
        - 0.12 * motion[:, :2].square().sum(1)
        - 0.7 * r[:, 2, 1].square()
        - impact
        - 0.25 * smooth
    )
    return 0.02 * score - 0.4 * (1 - survival), survival


def observation(actor, geo, state, history, mask, terrain=None):
    command = geo.command(state)
    if terrain is None:
        terrain = geo.actor_features(state)
    features = torch.cat((actor.norm(history, mask, command), terrain), 1)
    return command, terrain, features


def likelihood_ratio(log_probs, labels, values, survival):
    advantage = labels - torch.stack(values[:-1]).detach()
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    alive = torch.stack(survival).detach().cumprod(0)
    weights = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
    return (weights * torch.stack(log_probs) * advantage).mean()


def imagined_step(
    actor, critic, wm, geo, joints, state, history, mask, previous, terrain, noise, before=None, command=None
):
    if actor.tgi_feedback:
        command = geo.command(state) if command is None else command
        features = geo.reward.critic_features(state, before, command)
    else:
        command, terrain, features = observation(actor, geo, state, history, mask, terrain)
    value = critic(features).squeeze(-1)
    mean = actor.mean(history, mask, command, terrain)
    sample = mean + actor.imag_noise * noise
    action = actor.transform(sample).clamp(-10, 10)
    if actor.lr_coef:
        logp = -(sample.detach() - mean).square().sum(-1) / (2 * actor.imag_noise**2)
    target = joints.targets(action)
    following, prediction, force = dynamics_step(wm, geo, state, target, previous, with_force=True)
    contact = prediction[:, 70:72].sigmoid()
    reward, missing = geo.reward.score(following, command, contact, target, previous, force)
    if actor.single_frame:
        survival = 1 - geo.reward.termination(following, soft=True)
    else:
        survival = course_survival(geo, following)
    next_history = torch.cat(
        (history[:, 1:], frame(following, joints.default, target)[:, None]), 1
    )
    next_mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
    return (
        following,
        target,
        next_history,
        next_mask,
        value,
        features,
        reward,
        survival,
        terrain,
        contact,
        missing,
        *((logp,) if actor.lr_coef else ()),
    )


def imagined_loss(
    actor,
    critic,
    wm,
    geo,
    joints,
    mirror,
    batch,
    horizon,
    depth=None,
    step=imagined_step,
):
    state = unpack(batch["state"][:, 0])
    previous = batch["previous"][:, 0]
    history, mask = batch["history"], batch["history_mask"]
    rewards, alive, values, recorded, symmetry = [], [], [], [], []
    before = batch["contact"][:, 0]
    command = None
    if actor.single_frame:
        command = batch["command"][:, 0]
        command = torch.where(torch.rand_like(command[:, :1]) < .1, 0., command)
    log_probs = []
    events = []
    value_contact = before
    for _ in range(horizon):
        terrain = (depth(state) if command is None else depth(state, command)) if depth is not None else None
        noise = torch.randn(
            (len(history), 29), device=history.device, dtype=history.dtype
        )
        if actor.single_frame and not actor.lr_coef:
            noise = torch.zeros_like(noise)
        inputs = history.detach(), mask, geo.command(state).detach() if command is None else command
        contact_input = (value_contact, command) if actor.single_frame else ((value_contact,) if actor.tgi_feedback else ())
        state, previous, history, mask, value, features, reward, survival, terrain, contact, missing, *likelihood = (
            step(
                actor,
                critic,
                wm,
                geo,
                joints,
                state,
                history,
                mask,
                previous,
                terrain,
                noise,
                *contact_input,
            )
        )
        log_probs.extend(likelihood)
        values.append(value)
        recorded.append(features.detach())
        rewards.append(reward)
        alive.append(survival)
        symmetry.append((*inputs, terrain.detach()))
        events.append(touchdown_event(before, contact, missing))
        value_contact = contact
        before = contact.detach()

    terrain = (depth(state) if command is None else depth(state, command)) if depth is not None else None
    if actor.tgi_feedback:
        final_features = geo.reward.critic_features(state, value_contact, geo.command(state) if command is None else command)
    else:
        final_features = observation(actor, geo, state, history, mask, terrain)[2]
    values.append(critic(final_features).squeeze(-1))
    total, labels = flat_returns(rewards, alive, values, events)
    h, mask, cmd, terrain = [torch.cat(xs) for xs in zip(*symmetry, strict=True)]
    ids = torch.randint(len(h), (min(len(h), 4096),), device=h.device)
    h, mask, cmd, terrain = h[ids], mask[ids], cmd[ids], terrain[ids]
    if actor.tgi_feedback:
        feet = terrain.reshape(-1, 2, 51).flip(1)
        centers = torch.stack((feet[..., 0], -feet[..., 1]), -1)
        patches = feet[..., 2:].reshape(-1, 2, 7, 7).flip(-1).flatten(2)
        flipped = torch.cat((centers, patches), -1).flatten(1)
    else:
        flipped = terrain.reshape(-1, 2, 7, 5).flip(-1).flatten(1)
    original = actor.mean(h, mask, cmd, terrain)
    mirrored = actor.mean(mirror.observations(h), mask, cmd * mirror.command, flipped)
    loss = -total.mean() + 2.0 * (mirrored - mirror.action(original)).square().mean()
    if actor.lr_coef:
        loss = loss - actor.lr_coef * likelihood_ratio(log_probs, labels, values, alive)
    if actor.single_frame:
        recorded.append(final_features.detach())
    return loss, torch.stack(recorded).flatten(0, 1), labels.flatten(), torch.stack(events).float().mean()


class CourseActorGraph:
    """Capture one horizon with live network weights and fresh replay inputs."""

    def __init__(self, batch, depth, horizon, device):
        self.horizon = horizon
        self.stream = torch.cuda.Stream(device=device)
        self.graph = None
        self.warmups = 0
        self.batch = {
            key: torch.empty_like(batch[key])
            for key in ("state", "previous", "history", "history_mask", "contact", "command") if key in batch
        }
        self.prefix = {
            key: torch.empty_like(getattr(depth, key))
            for key in ("refs", "stamps", "start", "steps", "scratch")
        }

    def run(self, policy, batch, depth):
        for key, target in self.batch.items():
            target.copy_(batch[key])
        for key, target in self.prefix.items():
            target.copy_(getattr(depth, key))
        # Online FPM intentionally queries with current weights at replay starts.
        if not depth.sensor.fpm_online:
            initial, _ = depth.sensor.features(unpack(batch["state"][:, 0]), depth.refs)
            torch.testing.assert_close(initial, depth.recorded, atol=0, rtol=0)
            depth.sensor.paired_starts += len(initial)

        def rollout():
            fixed = FixedImaginedDepth(depth.sensor, *self.prefix.values())
            result = policy.loss(self.batch, self.horizon, fixed)
            result[0].backward()
            return (*result, fixed.valid, fixed.exposures)

        current = torch.cuda.current_stream(self.stream.device)
        if self.graph is None:
            self.stream.wait_stream(current)
            restore_gc = gc.isenabled()
            if restore_gc:
                gc.disable()
            try:
                with torch.cuda.stream(self.stream):
                    if self.warmups < 2:
                        outputs = rollout()
                    else:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=self.stream):
                            self.outputs = rollout()
                        self.graph = graph
                        graph.replay()
                        outputs = self.outputs
            finally:
                current.wait_stream(self.stream)
                if restore_gc:
                    gc.enable()
            self.warmups += 1
        else:
            self.graph.replay()
            outputs = self.outputs
        loss, features, labels, event_rate, valid, exposures = outputs
        depth.sensor.valid += valid
        depth.sensor.total += (self.horizon + 1) * len(self.batch["state"]) * depth.sensor.probes
        depth.sensor.imagined_exposures += int(exposures)
        return loss, features, labels, event_rate


class Imagination:
    def __init__(self, actor, wm, geo, joints, args):
        self.actor, self.wm, self.geo, self.joints = actor, wm, geo, joints
        self.ema = copy.deepcopy(actor).requires_grad_(False)
        self.mirror = Mirror(joints)
        width = 189 if actor.tgi_feedback else (FRAME + 1) * HISTORY + 3 + 70
        hidden, last = (512, 256) if actor.single_frame else (256, 128)
        self.critic = nn.Sequential(
            *([RunningNorm(width)] if actor.single_frame else []),
            nn.Linear(width, hidden),
            nn.ELU(),
            nn.Linear(hidden, last),
            nn.ELU(),
            nn.Linear(last, 1),
        ).to(joints.default.device)
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)
        self.actor_opts = tgi_optimizers(actor, "actor", args.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr)
        self.critic_epochs = args.critic_epochs
        self.actor_backend = args.actor_backend
        self.actor_step = (
            torch.compile(imagined_step, fullgraph=True, dynamic=False)
            if self.actor_backend != "eager"
            else imagined_step
        )
        self.graph = None

    def loss(self, batch, horizon, depth):
        return imagined_loss(
            self.actor,
            self.critic,
            self.wm,
            self.geo,
            self.joints,
            self.mirror,
            batch,
            horizon,
            depth,
            self.actor_step,
        )

    def update(self, batch, horizon, depth=None):
        if self.actor_backend == "cuda-graph" and (
            self.graph is None or self.graph.horizon != horizon
        ):
            self.graph = CourseActorGraph(
                batch, depth, horizon, self.joints.default.device
            )
        if self.graph is None or self.graph.graph is None:
            for opt in self.actor_opts:
                opt.zero_grad(set_to_none=True)
        with frozen(self.wm), frozen(self.critic):
            if self.graph is None:
                loss, features, labels, event_rate = self.loss(batch, horizon, depth)
            else:
                loss, features, labels, event_rate = self.graph.run(self, batch, depth)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite course imagination")
            if self.graph is None:
                loss.backward()
        actor_grad = nn.utils.clip_grad_norm_(
            self.actor.parameters(), 1.0, error_if_nonfinite=True
        )
        for opt in self.actor_opts:
            opt.step()
        with torch.no_grad():
            for average, param in zip(
                self.ema.parameters(),
                self.actor.parameters(),
                strict=True,
            ):
                average.lerp_(param, 0.005)
        if self.actor.single_frame:
            for dest, source in zip(self.ema.buffers(), self.actor.buffers(), strict=True):
                dest.copy_(source)
            self.critic[0].update(features)
            features = features[:len(labels)]
        for _ in range(self.critic_epochs):
            order = torch.randperm(len(labels), device=labels.device)
            for ids in order.chunk(4):
                self.critic_opt.zero_grad(set_to_none=True)
                value_loss = (
                    (self.critic(features[ids]).squeeze(-1) - labels[ids])
                    .square()
                    .mean()
                )
                value_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(), 1.0, error_if_nonfinite=True
                )
                self.critic_opt.step()
        return {
            "touchdown_event_fraction": event_rate.item(),
            "actor_loss": loss.item(),
            "actor_graph_captured": self.graph is not None
            and self.graph.graph is not None,
            "actor_grad": actor_grad.item(),
            "critic_loss": value_loss.item(),
        }


@torch.no_grad()
def evaluate(
    actor,
    config,
    rows,
    max_steps,
    seed,
    repeats=1,
    actor_observation="truth",
    pstm_backend="gpu",
    query_layout="pelvis",
    fpm_weights=None,
    fpm_online=False,
    fpm_active=True,
):
    if fpm_online and not fpm_active and query_layout != "tgi":
        query_layout = "feet"
    outcomes = []
    for row in rows:
        atlas = TerrainCourse(course_specs("validation", [row]))
        e = TerrainG1(
            len(KINDS) * repeats, config, atlas, max_steps=max_steps, seed=seed
        )
        geo = CourseGeometry(e.model, e.device, e.surface)
        reward_fn = e.feedback_reward or (TerrainReward(geo, e.joints) if actor.fused else None)
        sensor = None
        if actor_observation == "pstm":
            if pstm_backend == "gpu":
                sensor = GpuCourseDepth(
                    atlas, e.num_envs, e.device, replay_capacity=0,
                    query_layout=query_layout, fpm_weights=fpm_weights,
                    command=geo.command, fpm_online=fpm_online,
                    truth_map=e.feedback_reward if config.get("scan_source") == "truth" else None,
                    mark_unknown=config.get("scan_source") == "pstm",
                )
                if fpm_online and fpm_active:
                    sensor.fpm_active.fill_(True)
            else:
                sensor = CourseDepth(atlas, e.num_envs, e.device, replay_capacity=0)
        history = e.qpos.new_zeros(e.num_envs, HISTORY, FRAME)
        lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
        active = torch.ones(e.num_envs, device=e.device, dtype=torch.bool)
        success, fall, exit_lane = (torch.zeros_like(active) for _ in range(3))
        far = e.qpos[:, 0].clone() - e.origins[:, 0]
        contacts = torch.zeros(e.num_envs, 2, device=e.device, dtype=torch.bool)
        landings = e.steps.clone()
        edge = e.steps.clone()
        coverage = far.new_zeros(len(far))
        episode_return = torch.zeros_like(coverage)
        for tick in range(max_steps):
            raw = e.state()
            state = unpack(raw)
            prev = e.joints.from_controls(e.ctrl)
            history = torch.cat(
                (history[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]),
                1,
            )
            mask = e.steps[:, None] >= lag
            terrain = (
                sensor.observe(raw, e.steps, e.episode, tick)
                if sensor is not None
                else None
            )
            command = geo.command(state)
            if terrain is None:
                terrain = geo.actor_features(state)
            mean = actor.mean(history, mask, command, terrain)
            following, target, failed, terminal = e.step(
                actor.transform(mean).clamp(-10, 10)
            )
            success |= active & e.passed
            fall |= active & e.fallen
            exit_lane |= active & e.exited
            far = torch.where(
                active, torch.maximum(far, following[:, 0] - e.origins[:, 0]), far
            )
            struck = torch.zeros_like(contacts)
            for load in e.loads.unbind(1):
                following_contact = torch.where(contacts, load > 10, load >= 35)
                struck |= ~contacts & following_contact
                contacts = following_contact
            if reward_fn is not None:
                forces = e.foot_forces.mean(1) if e.foot_forces is not None else e.loads.mean(1).unsqueeze(-1)
                reward_contacts = e.foot_forces[:, -1].norm(dim=-1) > 1.0 if actor.single_frame else contacts
                reward, _ = reward_fn.score(
                    unpack(following), command, reward_contacts.float(), target, prev, forces
                )
                episode_return += active * reward
            struck &= active[:, None]
            on_course = (following[:, 0] - e.origins[:, 0] > 1.85)[:, None]
            struck &= on_course
            sole = geo.support_fraction(unpack(following))
            landings += struck.sum(1)
            edge += (struck & (sole < 0.75)).sum(1)
            coverage += (sole * struck).sum(1)
            active &= ~(failed | terminal)
            if not active.any():
                break
        for i in range(e.num_envs):
            patch_id, cfg = atlas.specs[i % len(KINDS)]
            outcomes.append(
                dict(
                    **({"tgi_return": float(episode_return[i])} if reward_fn is not None else {}),
                    patch=patch_id,
                    kind=cfg.kind,
                    difficulty=cfg.difficulty,
                    passed=bool(success[i]),
                    fell=bool(fall[i]),
                    exited=bool(exit_lane[i]),
                    farthest_m=float(far[i]),
                    steps_with_load=int(landings[i]),
                    low_coverage_steps=int(edge[i]),
                    coverage_sum=float(coverage[i]),
                )
            )
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--actor-batch", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=5000)
    parser.add_argument("--wm-warmup", type=int, default=300)
    parser.add_argument("--wm-updates", type=int, default=8)
    parser.add_argument("--critic-epochs", type=int, default=5)
    parser.add_argument("--actor-horizon", type=int, default=32)
    parser.add_argument("--fixed-actor-horizon", action="store_true")
    parser.add_argument("--horizon-stage-rounds", type=int, default=50)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--wm-lr", type=float, default=2e-4)
    parser.add_argument("--actor-lr", type=float, default=2e-4)
    parser.add_argument("--critic-lr", type=float, default=2e-4)
    parser.add_argument("--train-rows", type=int, nargs="+", default=list(range(12)))
    parser.add_argument("--variants", type=int, choices=(1, 2), default=2)
    parser.add_argument("--eval-rows", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--episode-steps", type=int, default=1050)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=108)
    parser.add_argument(
        "--compile-wm", action="store_true", help="Alias for --wm-backend compile"
    )
    parser.add_argument("--wm-backend", choices=("eager", "compile", "cuda-graph"))
    parser.add_argument(
        "--actor-backend", choices=("eager", "compile", "cuda-graph"), default="eager"
    )
    parser.add_argument("--profile-phases", action="store_true")
    parser.add_argument(
        "--actor-observation", choices=("truth", "pstm")
    )
    parser.add_argument("--pstm-backend", choices=("gpu", "reference"), default="gpu")
    parser.add_argument("--query-layout", choices=("pelvis","feet","fpm","tgi"))
    parser.add_argument("--freeze-wm", action="store_true")
    parser.add_argument("--reset-terrain-heads", action="store_true")
    parser.add_argument(
        "--fpm-weights",
        help="Frozen pre-action foothold predictor from pretrain_footholds or calibrate_footholds. "
             "A terrain checkpoint can supply its embedded FPM.",
    )
    parser.add_argument("--fpm-online", action="store_true", help="Train root-frame FPM on physical replay")
    parser.add_argument("--fpm-bootstrap", type=int)
    parser.add_argument("--fpm-label-every", type=int, default=25)
    parser.add_argument("--fpm-steps", type=int, default=8)
    parser.add_argument("--fpm-batch", type=int, default=4096)
    parser.add_argument("--lr-coef", type=float, default=.1)
    parser.add_argument("--scan-source", choices=("truth", "pstm"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    source_tgi = bool(checkpoint["config"].get("tgi_feedback"))
    if args.fpm_bootstrap is None:
        args.fpm_bootstrap = checkpoint.get("run", {}).get("fpm_bootstrap", 1500) if source_tgi else 1500
    if args.query_layout is None:
        args.query_layout = "pelvis" if args.actor_observation is not None and not source_tgi else "tgi"
    tgi = args.query_layout == "tgi"
    args.scan_source = args.scan_source or checkpoint["config"].get("scan_source", "truth")
    args.fixed_actor_horizon |= tgi
    if not math.isfinite(args.lr_coef) or args.lr_coef < 0:
        parser.error("lr-coef must be nonnegative")
    args.actor_observation = args.actor_observation or ("pstm" if tgi else "truth")
    args.fpm_online |= tgi
    if args.fpm_online and args.query_layout not in ("tgi", "fpm"):
        parser.error("--fpm-online requires --query-layout fpm")
    if args.fpm_bootstrap < 0 or min(args.fpm_label_every, args.fpm_steps, args.fpm_batch) < 1:
        parser.error("Invalid FPM schedule")
    if args.query_layout in ("feet","fpm","tgi") and (args.actor_observation != "pstm" or args.pstm_backend != "gpu"):
        parser.error("Foot windows require GPU PSTM")
    if args.compile_wm and args.wm_backend not in (None, "compile"):
        parser.error("--compile-wm is an alias for --wm-backend compile")
    args.wm_backend = args.wm_backend or ("compile" if args.compile_wm else "eager")
    if args.actor_backend == "cuda-graph" and (
        args.actor_observation != "pstm" or args.pstm_backend != "gpu"
    ):
        parser.error("Actor CUDA Graph requires GPU PSTM")
    if not 8 <= args.actor_horizon <= 32 or args.wm_warmup >= args.rounds:
        parser.error("Use an imagination horizon of 8–32 and leave rounds after warmup")
    if (
        min(
            args.envs,
            args.batch,
            args.actor_batch,
            1 if args.steps is None else args.steps,
            args.wm_updates,
            args.critic_epochs,
            args.horizon_stage_rounds,
            args.episode_steps,
            args.save_every,
        )
        <= 0
    ):
        parser.error("Run sizes must be positive")

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    source_online = bool(checkpoint.get("run", {}).get("fpm_online", False))
    fpm_weights = None
    if args.query_layout in ("tgi", "fpm"):
        if args.fpm_weights:
            fpm_weights = torch.load(args.fpm_weights, map_location="cpu", weights_only=True)
        elif source_online == args.fpm_online:
            fpm_weights = checkpoint.get("fpm")
        if not args.fpm_online and fpm_weights is None:
            parser.error("Supply pelvis-heading FPM weights or use --fpm-online")
        if fpm_weights is not None and ("norm.count" in fpm_weights) != args.fpm_online:
            parser.error("FPM checkpoint coordinate frame does not match --fpm-online")
    config = dict(checkpoint["config"], tgi_feedback=tgi, tgi_recipe=tgi, scan_source=args.scan_source, lr_coef=args.lr_coef)
    course_source = "run" in checkpoint and "ema" in checkpoint
    iteration = (
        checkpoint["run"]["initial_iteration"]
        if course_source
        else checkpoint["iteration"]
    )
    if config.get("stage") != "E6" or iteration != 5000:
        parser.error("Use E6 5k or a terrain checkpoint derived from E6 5k")
    if args.fpm_online and not config.get("force_head"):
        parser.error("Online FPM requires per-foot 3D force sensors")
    args.output.mkdir(parents=True, exist_ok=False)
    run = {
        **vars(args),
        "checkpoint": str(args.checkpoint),
        "output": str(args.output),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "initial_iteration": iteration,
        "source_course_round": checkpoint["round"] if course_source else None,
        "history": HISTORY,
        "architecture": "E6 contact world model with differentiable imagination",
        "world_model_observation": "truth",
        "finish_m": FINISH,
    }
    (args.output / "config.json").write_text(json.dumps(run, indent=2) + "\n")

    atlas = TerrainCourse(course_specs("train", args.train_rows, args.variants))
    env = TerrainG1(
        args.envs,
        config,
        atlas,
        max_steps=args.episode_steps,
        training=True,
        seed=args.seed,
    )
    if tgi and checkpoint.get("course_sampler") is not None:
        saved = checkpoint["course_sampler"]
        if saved["tiles"] == [name for name, _ in atlas.specs]:
            env.curriculum.count.copy_(saved["count"])
            env.curriculum.outcomes.copy_(saved["outcomes"])
    geo = CourseGeometry(env.model, env.device, env.surface)
    if tgi:
        def travel_command(state):
            yaw = torch.atan2(state[1][:, 1, 0], state[1][:, 0, 0])
            error = env.travel_heading - yaw
            return torch.stack((torch.full_like(yaw, .45), torch.zeros_like(yaw),
                                torch.atan2(error.sin(), error.cos()).clamp(-1, 1)), 1)
        geo.command = travel_command
    geo.reward = env.feedback_reward or TerrainReward(geo, env.joints)
    weights = dict(checkpoint["ema"] if course_source else checkpoint["policy"]["ema"])
    keep_skip = "terrain_residual.weight" in weights and not args.reset_terrain_heads and not tgi
    config = dict(config, course_fused_actor=True, course_legacy_skip=keep_skip)
    actor = StepActor(config).to(env.device)
    old = weights["net.0.weight"]
    width = 102 if tgi else 70
    proprio_width = actor.net[0].in_features - width
    if tgi and not checkpoint["config"].get("tgi_recipe"):
        # Exact preactivation on a constant, fully populated E6 history.
        frame_end = HISTORY * FRAME
        bias = old[:, frame_end:frame_end + HISTORY].sum(1)
        weights["net.0.bias"] = weights["net.0.bias"] + bias
        single = old[:, :frame_end].reshape(len(old), HISTORY, FRAME).sum(1)
        cmd_end = frame_end + HISTORY + 3
        terrain = old[:, cmd_end:] if source_tgi and not args.reset_terrain_heads else old.new_zeros(len(old), 102)
        weights["net.0.weight"] = torch.cat((single, old[:, cmd_end-3:cmd_end], terrain), 1)
        weights.update({"extra_norm." + k: v for k, v in actor.extra_norm.state_dict().items()})
    elif checkpoint["config"].get("tgi_recipe") and not tgi:
        expanded = old.new_zeros(len(old), proprio_width + width)
        expanded[:, (HISTORY-1)*FRAME:HISTORY*FRAME] = old[:, :FRAME]
        expanded[:, proprio_width-3:proprio_width] = old[:, FRAME:FRAME+3]
        weights["net.0.weight"] = expanded
        weights = {k: v for k, v in weights.items() if not k.startswith("extra_norm.")}
    elif old.shape[1] == proprio_width or source_tgi != tgi or args.reset_terrain_heads:
        weights["net.0.weight"] = nn.functional.pad(old[:, :proprio_width], (0, width))
    if not keep_skip:
        weights.pop("terrain_residual.weight", None)
        weights.pop("terrain_residual.bias", None)
    actor.load_state_dict(weights)
    model = new_model(env.device, config)
    model.load_state_dict(checkpoint["model"])
    wm_opts = tgi_optimizers(model, "world", args.wm_lr)
    policy = Imagination(actor, model, geo, env.joints, args)
    if course_source and bool(checkpoint["config"].get("tgi_recipe")) == tgi and source_tgi == tgi and checkpoint["config"].get("course_fused_actor") and not args.reset_terrain_heads:
        policy.critic.load_state_dict(checkpoint["critic"])
    depth = None
    if args.actor_observation == "pstm":
        if args.pstm_backend == "gpu":
            depth = GpuCourseDepth(
                atlas,
                args.envs,
                env.device,
                actor_batch=args.actor_batch,
                horizon=args.actor_horizon, query_layout=args.query_layout, fpm_weights=fpm_weights, command=geo.command,
                fpm_online=args.fpm_online,
                truth_map=geo.reward if tgi and args.scan_source == "truth" else None,
                mark_unknown=tgi and args.scan_source == "pstm",
            )
        else:
            depth = CourseDepth(atlas, args.envs, env.device)
    collector = Collector(env, actor, seed=args.seed + 1, course=geo, depth=depth)
    rng = torch.Generator(device=env.device).manual_seed(args.seed + 2)
    fpm_trainer = OnlineFootholdTrainer(depth.predictor) if args.fpm_online else None
    fpm_offset = checkpoint["fpm_round"] if source_online and not args.fpm_weights else 0
    if fpm_trainer and source_online and not args.fpm_weights:
        fpm_trainer.optimizer.load_state_dict(checkpoint["fpm_optimizer"])
    fpm_active = args.fpm_bootstrap == 0 or fpm_offset > args.fpm_bootstrap
    if fpm_trainer:
        depth.fpm_active.fill_(fpm_active)
        fpm_weights = depth.predictor.state_dict()
    fpm_rng = torch.Generator(device=env.device).manual_seed(args.seed + 4)

    wm_graph = args.wm_backend == "cuda-graph"
    wm_loss = training_losses
    if args.wm_backend != "eager":
        wm_loss = torch.compile(
            training_losses,
            fullgraph=True,
            dynamic=False,
            mode="reduce-overhead" if wm_graph else "default",
        )

    if args.eval_rows:
        (args.output / "before.json").write_text(
            json.dumps(
                evaluate(
                    policy.ema,
                    config,
                    args.eval_rows,
                    args.episode_steps,
                    args.seed + 3,
                    actor_observation=args.actor_observation,
                    pstm_backend=args.pstm_backend, query_layout=args.query_layout, fpm_weights=fpm_weights,
                    fpm_online=args.fpm_online, fpm_active=fpm_active,
                ),
                indent=2,
            )
            + "\n"
        )
    if tgi:
        collector.collect(64, update_norm=True)
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    wm_updates, actor_updates = 0, 0
    device_peak = 0
    with (args.output / "metrics.jsonl").open("w", buffering=1) as log:
        for iteration in range(1, args.rounds + 1):
            phase_start = perf_counter()
            if fpm_trainer:
                fpm_round = fpm_offset + iteration
                fpm_active = fpm_round > args.fpm_bootstrap
                depth.fpm_active.fill_(fpm_active)
            step_count = args.steps or (2 + (iteration % 2 == 0))
            if tgi:
                age = fpm_offset + iteration - 1
                decay = .55 + .45 * math.cos(math.pi * min(age / 100000, 1.))
                muon = 4 - 3 * min(age / 1700, 1.)
                for opt, rate in zip((*wm_opts, *policy.actor_opts, policy.critic_opt),
                                     (args.wm_lr, args.wm_lr, args.actor_lr * muon,
                                      args.actor_lr, args.critic_lr), strict=True):
                    for group in opt.param_groups:
                        group["lr"] = rate * decay
            stats = collector.collect(
                step_count, policy_version=actor_updates, update_norm=tgi
            )
            if args.profile_phases:
                torch.cuda.synchronize()
                collected = perf_counter()
            losses = []
            for _ in range(0 if args.freeze_wm else args.wm_updates):
                batch = collector.replay.sample(args.batch, generator=rng)
                if batch is None:
                    break
                losses.append(
                    update(
                        model, geo, wm_opts, batch, loss_fn=wm_loss, cuda_graph=wm_graph
                    )
                )
                wm_updates += 1
            row = dict(
                round=iteration,
                transitions=collector.replay.count * args.envs,
                wm_updates=wm_updates,
                actor_updates=actor_updates,
                falls_or_exits=int(stats[0]),
            )
            if args.profile_phases:
                torch.cuda.synchronize()
                modeled = perf_counter()
                row.update(collect_s=collected - phase_start, wm_s=modeled - collected)
            if losses:
                row.update(
                    zip(
                        ("wm_loss", "delta_mse", "contact_bce", "wm_grad"),
                        torch.stack(losses).mean(0).tolist(),
                        strict=True,
                    )
                )
            if fpm_trainer:
                row["fpm_active"] = fpm_active
                if min(collector.replay.count, collector.replay.capacity) > 100:
                    if fpm_trainer.starts is None or (fpm_round - 1) % args.fpm_label_every == 0:
                        fpm_trainer.refresh(collector.replay, geo)
                    fpm_loss = fpm_trainer.update(
                        collector.replay, args.fpm_batch, args.fpm_steps, fpm_rng
                    )
                    if fpm_loss is not None:
                        row["fpm_loss"] = fpm_loss.item()
            if (losses or args.freeze_wm) and iteration > args.wm_warmup:
                starts = collector.replay.sample(
                    args.actor_batch, generator=rng, starts_only=True
                )
                horizon = args.actor_horizon
                if not args.fixed_actor_horizon:
                    horizon = min(
                        horizon,
                        8
                        + 8
                        * (
                            (iteration - args.wm_warmup - 1)
                            // args.horizon_stage_rounds
                        ),
                    )
                branch = (
                    depth.branch(collector.replay, starts)
                    if depth is not None
                    else None
                )
                row.update(policy.update(starts, horizon, branch), horizon=horizon)
                actor_updates += 1
                row["actor_updates"] = actor_updates
            if args.profile_phases:
                torch.cuda.synchronize()
                free, total = torch.cuda.mem_get_info()
                device_peak = max(device_peak, total - free)
                row.update(
                    actor_critic_s=perf_counter() - modeled,
                    cuda_device_used_bytes=total - free,
                    cuda_device_peak_sampled_bytes=device_peak,
                )
            row["time_s"] = perf_counter() - started
            row["steps_per_second"] = row["transitions"] / row["time_s"]
            row["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
            if depth is not None:
                row.update(depth.metrics())
            print(json.dumps(row, allow_nan=False), file=log)
            if iteration == 1 or iteration % 25 == 0 or iteration == args.rounds:
                print(json.dumps(row, allow_nan=False), flush=True)
            if iteration % args.save_every == 0 or iteration == args.rounds:
                temporary = args.output / "checkpoint.tmp"
                torch.save(
                    dict(
                        round=iteration,
                        course_sampler=dict(tiles=[name for name, _ in atlas.specs], count=env.curriculum.count,
                                            outcomes=env.curriculum.outcomes) if tgi else None,
                        fpm=fpm_weights,
                        fpm_round=fpm_offset + iteration if fpm_trainer else 0,
                        fpm_optimizer=fpm_trainer.optimizer.state_dict() if fpm_trainer else None,
                        config=config,
                        run=run,
                        model=model.state_dict(),
                        actor=actor.state_dict(),
                        ema=policy.ema.state_dict(),
                        critic=policy.critic.state_dict(),
                        wm_optimizers=[opt.state_dict() for opt in wm_opts],
                        actor_optimizers=[opt.state_dict() for opt in policy.actor_opts],
                        critic_optimizer=policy.critic_opt.state_dict(),
                    ),
                    temporary,
                )
                temporary.replace(args.output / "latest.pt")
    if args.eval_rows:
        (args.output / "after.json").write_text(
            json.dumps(
                evaluate(
                    policy.ema,
                    config,
                    args.eval_rows,
                    args.episode_steps,
                    args.seed + 3,
                    actor_observation=args.actor_observation,
                    pstm_backend=args.pstm_backend, query_layout=args.query_layout, fpm_weights=fpm_weights,
                    fpm_online=args.fpm_online, fpm_active=fpm_active,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
