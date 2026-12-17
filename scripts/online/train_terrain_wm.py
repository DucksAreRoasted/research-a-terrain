"""Train on six terrain families from scratch or migrate a legacy checkpoint."""

import argparse
from contextlib import nullcontext
import copy
import gc
import hashlib
import json
import math
import signal
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from research_a.models.rollout import heading, unpack
from research_a.online import btp_routes
from research_a.online.collector import Collector, proprioception
from research_a.online.course_depth import CourseDepth
from research_a.online.course_reward import TerrainReward, touchdown_event
from research_a.online.dynamics import dynamics_step, new_model, training_losses, update
from research_a.online.footholds import OnlineFootholdTrainer
from research_a.online.gpu_course_depth import FixedImaginedDepth, GpuCourseDepth, GpuImaginedDepth
from research_a.online.low_step import StepActor
from research_a.online.start_sampling import assign_imagination_command, sample_starts
from research_a.online.wm_terrain import WIDTH, fit_terrain, load_world
from research_a.online.normalization import RunningNorm
from research_a.online.optimization import tgi_optimizers
from research_a.online.overlap import Overlap
from research_a.online.policy import Mirror, flat_returns, frame, frozen
from research_a.online.replay import FRAME, HISTORY
from research_a.online.transfer import assess, full_milestone, migrate_e6, protect_gait, save_round
from research_a.online.terrain_course import (
    FINISH,
    HALF_WIDTH,
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from research_a.online.course_ppo import PhysicalPPO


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
    actor, critic, wm, geo, joints, state, history, mask, previous, terrain, noise, before=None, command=None,
    prior_age=None, motion=None,
):
    if actor.tgi_feedback:
        command = geo.command(state) if command is None else command
        features = geo.reward.critic_features(state, before, command)
    else:
        command, terrain, features = observation(actor, geo, state, history, mask, terrain)
    value = critic(features).squeeze(-1)
    mean = (actor.mean(history, mask, command, terrain, motion)
            if motion is not None else actor.mean(history, mask, command, terrain))
    sample = mean + actor.imag_noise * noise
    action = actor.transform(sample).clamp(-10, 10)
    if actor.lr_coef:
        logp = -(sample.detach() - mean).square().sum(-1) / (2 * actor.imag_noise**2)
    target = joints.targets(action)
    following, prediction, force = dynamics_step(wm, geo, state, target, previous, with_force=True)
    contact = prediction[:, 70:72].sigmoid()
    reward, missing = geo.reward.score(following, command, contact, target, previous, force,
                                       prior_age=prior_age)
    if getattr(geo, "work_weight", 0.0):
        reward = reward - geo.work_weight * geo.work(state, following, target) / geo.work.weight
    if actor.recipe:
        survival = 1 - geo.reward.termination(following, soft=True)
        if actor.rising_edge:
            reward = reward + geo.reward.rising_edge_reward(state, following, contact)
        if actor.directed_reward:
            reward = reward + 2*(following[0][:, 0]-state[0][:, 0]).clamp(-.02,.02) - (1-survival)
    else:
        survival = course_survival(geo, following)
    next_frame = frame(following, joints.default, target)
    if getattr(actor, "sensor_noise", False):
        from research_a.online.sensor_noise import imu
        next_frame = imu(next_frame, paired=getattr(geo, "tri_paired", False))
    next_history = torch.cat((history[:, 1:], next_frame[:, None]), 1)
    next_mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
    extra = ()
    if motion is not None:
        from research_a.online.m8 import push
        extra = (push(motion, next_frame[:, 38:67], force[..., 2]),)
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
        *extra, *((logp,) if actor.lr_coef else ()),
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
    tri_trace=None,
    depth_events=None,
):
    state = unpack(batch["state"][:, 0])
    previous = batch["previous"][:, 0]
    history, mask = batch["history"], batch["history_mask"]
    rewards, alive, values, recorded, symmetry = [], [], [], [], []
    before = batch["contact"][:, 0]
    # Existing stance at an imagination start has unknown age, not a new landing.
    age = (before.int() * 8) if geo.reward.margin_weight else None
    command = None
    if actor.recipe:
        command = batch["imagination_command"]
    log_probs = []
    events = []
    value_contact = before
    before_event = torch.ones_like(before[:, 0], dtype=torch.bool)
    gpu_depth = isinstance(depth, (GpuImaginedDepth, FixedImaginedDepth))
    route = batch["route"][:, 0] if "route" in batch else None
    if route is not None:
        moving = command.ne(0).any(1, keepdim=True)
        if route.shape[1] == btp_routes.M5_WIDTH:
            moving = torch.ones_like(moving)
    motion = batch.get("motion")
    motion_frames = []
    recovery = []
    for t in range(horizon):
        if route is not None:
            prior_state = state
            command = torch.where(moving, btp_routes.command(state, route, t), 0.).detach()
        terrain = None
        if depth_events:
            depth_events[t][0].record()
        if gpu_depth:
            terrain = depth(state, command, before_event=before_event)
        elif depth is not None:
            terrain = depth(state)
        if depth_events:
            depth_events[t][1].record()
        noise = torch.randn(
            (len(history), 29), device=history.device, dtype=history.dtype
        )
        if getattr(geo, "tri_paired", False):
            noise = noise[:len(noise)//2].repeat(2, 1)
        if actor.recipe and not actor.lr_coef:
            noise = torch.zeros_like(noise)
        inputs = history.detach(), mask, geo.command(state).detach() if command is None else command
        contact_input = (value_contact, command) if actor.recipe else ((value_contact,) if actor.tgi_feedback else ())
        if age is not None:
            contact_input = (*contact_input, age)
        if motion is not None:
            motion_frames.append(motion.detach())
            contact_input = (value_contact, command, age, motion)
            if t in (8, 16, 24) and not getattr(actor, "anticipate", False):
                from research_a.online.m8 import joint_input
                base = actor.encode(history, mask, command, terrain[:, :200])
                obs = joint_input(base, terrain[:, 200:], motion)
                prob = geo.m8_value(obs).sigmoid()
                # Only score in-distribution forward starts, without a gradient through eligibility.
                valid = (command[:, 0] > .2) & (route[:, 9] != 4)
                recovery.append(((1-prob) * valid * torch.stack(alive).detach().prod(0)).mean())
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
        if motion is not None:
            motion = likelihood.pop(0)
        if tri_trace is not None:
            tri_trace.append((terrain.detach(), previous.detach(), survival.detach()))
        log_probs.extend(likelihood)
        values.append(value)
        recorded.append(features.detach())
        if route is not None:
            reward = reward + btp_routes.route_adjustment(prior_state, state, command, route, t)
        rewards.append(reward)
        alive.append(survival)
        # BTP encodes only the last proprioceptive frame. Avoid concatenating
        # four unused history frames across the whole horizon for the mirror loss.
        if getattr(actor, "btp_head", None) is not None and actor.single_frame:
            inputs = inputs[0][:, -1:], inputs[1][:, -1:], inputs[2]
        symmetry.append((*inputs, terrain.detach()))
        events.append(touchdown_event(before, contact, missing))
        before_event = before_event & ~events[-1]
        value_contact = contact
        before = contact.detach()
        if age is not None:
            age = torch.where(before >= .5, age + 1, 0)

    if route is not None:
        command = torch.where(moving, btp_routes.command(state, route, horizon), 0.).detach()
    if actor.tgi_feedback:
        final_features = geo.reward.critic_features(state, value_contact, geo.command(state) if command is None else command)
    else:
        if gpu_depth:
            terrain = depth(state, command, terminal=True)
        else:
            terrain = depth(state) if depth is not None else None
        final_features = observation(actor, geo, state, history, mask, terrain)[2]
    values.append(critic(final_features).squeeze(-1))
    total, labels = flat_returns(
        rewards, alive, values, events, event_delay=geo.reward.touchdown_delay,
        recovery_weight=geo.reward.recovery_weight,
    )
    if getattr(actor, "gated", False):
        # The physical minibatch already carries the mirror constraint.
        loss = -total.mean()
        if actor.lr_coef:
            loss = loss - actor.lr_coef * likelihood_ratio(log_probs, labels, values, alive)
        return loss, None, None, torch.stack(events).float().mean()
    h, mask, cmd, terrain = [torch.cat(xs) for xs in zip(*symmetry, strict=True)]
    ids = torch.randint(len(h), (min(len(h), 4096),), device=h.device)
    h, mask, cmd, terrain = h[ids], mask[ids], cmd[ids], terrain[ids]
    if actor.tgi_feedback:
        local = terrain[:, :actor.scan_width] if getattr(actor, "btp_head", None) is not None else terrain
        feet = local.reshape(len(terrain), 2, -1).flip(1)
        centers = torch.stack((feet[..., 0], -feet[..., 1]), -1)
        patches = feet[..., 2:].reshape(len(feet), 2, -1, 7, 7).flip(-1).flatten(2)
        flipped = torch.cat((centers, patches), -1).flatten(1)
        if getattr(actor, "btp_head", None) is not None:
            from research_a.online.btp import mirror_corridor
            flipped = torch.cat((flipped, mirror_corridor(terrain[:, actor.scan_width:])), 1)
    else:
        flipped = terrain.reshape(-1, 2, 7, 5).flip(-1).flatten(1)
    if motion is not None:
        from research_a.online.m8 import mirror_motion
        mh = torch.cat(motion_frames)[ids]
        original = actor.mean(h, mask, cmd, terrain, mh)
        mirrored = actor.mean(mirror.observations(h), mask, cmd * mirror.command, flipped, mirror_motion(mh, mirror))
    else:
        original = actor.mean(h, mask, cmd, terrain)
        mirrored = actor.mean(mirror.observations(h), mask, cmd * mirror.command, flipped)
    loss = -total.mean() + 2.0 * (mirrored - mirror.action(original)).square().mean()
    if getattr(actor, "anticipate", False):
        from research_a.online.anticipation import forecast_loss
        loss = loss + .1 * forecast_loss(actor, batch)
    if recovery:
        loss = loss + .05 * torch.stack(recovery).mean()
    if actor.lr_coef:
        loss = loss - actor.lr_coef * likelihood_ratio(log_probs, labels, values, alive)
    if actor.recipe:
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
            for key in ("state", "previous", "history", "history_mask", "contact", "command", "imagination_command", "route", "motion",
                        "observed_scan", "future_target", "future_valid") if key in batch
        }
        self.prefix = {
            key: torch.empty_like(getattr(depth, key))
            for key in ("refs", "stamps", "start", "steps", "scratch")
        }

        if getattr(depth, "rows", None) is not None:
            self.prefix["rows"] = torch.empty_like(depth.rows)

    def run(self, policy, batch, depth, *, edited_rollout=None):
        if depth.generation != depth.sensor.generation:
            raise RuntimeError("Expired depth branch before graph replay")
        for key, target in self.batch.items():
            target.copy_(batch[key])
        for key, target in self.prefix.items():
            target.copy_(getattr(depth, key))
        # Online FPM intentionally queries with current weights at replay starts.
        if depth.recorded is not None and not depth.sensor.fpm_online:
            initial, _ = depth.sensor.features(unpack(batch["state"][:, 0]), depth.refs)
            torch.testing.assert_close(initial, depth.recorded, atol=0, rtol=0)
            depth.sensor.paired_starts += len(initial)

        def rollout():
            fixed = FixedImaginedDepth(depth.sensor, *self.prefix.values())
            if edited_rollout is not None:
                return (*edited_rollout(self.batch, fixed), fixed.exposures)
            result = policy.loss(self.batch, self.horizon, fixed)
            if policy.timing:
                policy.timing[1].record()
            result[0].backward()
            if policy.timing:
                policy.timing[2].record()
            return (*result, fixed.exposures)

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
        depth.sensor.imagined_exposures += int(outputs[-1])
        return outputs[:-1]


class BFloatMLP(nn.Sequential):
    """Keep FP32 parameters, state integration and losses. Preserve checkpoint keys."""

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().forward(x).float()


class Imagination:
    def __init__(self, actor, wm, geo, joints, args):
        self.actor, self.wm, self.geo, self.joints = actor, wm, geo, joints
        self.ema = copy.deepcopy(actor).requires_grad_(False)
        self.mirror = Mirror(joints)
        width = 189 if actor.tgi_feedback else (FRAME + 1) * HISTORY + 3 + 70
        hidden, last = (512, 256) if actor.recipe else (256, 128)
        self.critic = nn.Sequential(
            *([RunningNorm(width)] if actor.recipe else []),
            nn.Linear(width, hidden),
            nn.ELU(),
            nn.Linear(hidden, last),
            nn.ELU(),
            nn.Linear(last, 1),
        ).to(joints.default.device)
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)
        self.actor_opts = () if getattr(actor, "gated", False) else tgi_optimizers(actor, "actor", args.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr)
        self.critic_epochs = args.critic_epochs
        self.use_critic_graph = getattr(args, "critic_graph", False)
        self.critic_graph = None
        self.check_graph = getattr(args, "check_graph", False)
        # External events are replayed by CUDA Graph, including the backward boundary.
        self.timing = ([torch.cuda.Event(enable_timing=True, external=True) for _ in range(5)]
                       if getattr(args, "profile_policy", False) else None)
        self.depth_events = []
        self.actor_backend = args.actor_backend
        compiler = getattr(args, "actor_compiler", "inductor")
        # Match eager CUDA RNG for IMU noise and preserve autocast rounding.
        options = ({"fallback_random": True, "emulate_precision_casts": True}
                   if compiler == "inductor" else None)
        self.actor_step = (
            torch.compile(imagined_step, fullgraph=True, dynamic=False,
                          backend=compiler, options=options)
            if self.actor_backend != "eager"
            else imagined_step
        )
        self.graph = None
        self.tri_graph = None

    def edited_gradients(self, tri, pair, horizon):
        # Keep the original backward's grad buffers intact until the one joint update.
        params = [p for p in self.actor.parameters() if p.requires_grad]

        def rollout(batch, depth):
            trace = []
            loss = imagined_loss(
                self.actor, self.critic, self.wm, tri.geo, self.joints,
                self.mirror, batch, horizon, depth, tri_trace=trace,
            )[0]
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            return loss.detach(), grads, trace

        # Do not pad short batches: duplicate examples would bias normalization.
        if self.graph is None or len(pair.indices) != tri.limit:
            return (*rollout(pair.batch, pair.depth), False)
        if self.tri_graph is None or self.tri_graph.horizon != horizon:
            self.tri_graph = CourseActorGraph(pair.batch, pair.depth, horizon, self.joints.default.device)
            self.tri_graph.stream = self.graph.stream
            self.tri_graph.checked = False
        graph = self.tri_graph
        check = graph.graph is not None and not graph.checked
        if check:
            rng = torch.cuda.get_rng_state()
        loss, grads, trace = graph.run(self, pair.batch, pair.depth, edited_rollout=rollout)
        if check:
            # Verify a fresh prefix after capture, including random draws and backward.
            # The caller restores the original actor RNG on exit.
            torch.cuda.set_rng_state(rng)
            ref, expected, _ = rollout(pair.batch, pair.depth)
            torch.testing.assert_close(loss, ref, atol=1e-4, rtol=1e-4)
            if [g is None for g in grads] != [g is None for g in expected]:
                raise RuntimeError("TRI graph changed actor parameter usage")
            actual = torch.cat([g.flatten() for g in grads if g is not None])
            target = torch.cat([g.flatten() for g in expected if g is not None])
            error = (actual - target).norm() / target.norm().clamp_min(1e-8)
            print(json.dumps(dict(tri_graph_loss=loss.item(), tri_eager_loss=ref.item(),
                                  tri_relative_gradient_error=error.item())), flush=True)
            if not error < .001:
                raise RuntimeError("TRI graph gradient differs from eager reference")
            graph.checked = True
        return loss, grads, trace, graph.graph is not None

    def loss(self, batch, horizon, depth):
        if self.timing and len(self.depth_events) != horizon:
            self.depth_events = [
                [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
                for _ in range(horizon)
            ]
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
            depth_events=self.depth_events,
        )

    def update(self, batch, horizon, depth=None, *, tri=None, pair=None, tri_weight=0.):
        if self.timing:
            self.timing[0].record()
        tri_stats = {"tri_pairs": 0} if tri is not None else {}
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
                if self.timing:
                    self.timing[1].record()
            else:
                check = self.check_graph and self.graph.graph is not None
                if check:
                    rng = torch.cuda.get_rng_state()
                loss, features, labels, event_rate = self.graph.run(self, batch, depth)
                if check:
                    # Replay the identical batch, random draws and weights eagerly.
                    # autograd.grad leaves the captured gradient buffers in place.
                    params = [p for p in self.actor.parameters() if p.requires_grad]
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.cuda.set_rng_state(rng)
                        probe = copy.copy(depth)
                        probe.refs, probe.stamps = depth.refs.clone(), depth.stamps.clone()
                        uncaptured = self.loss(batch, horizon, probe)
                        reference = torch.cat([g.flatten() for g in torch.autograd.grad(uncaptured[0], params)])
                        captured = torch.cat([p.grad.flatten() for p in params])
                        capture_error = (captured-reference).norm()/reference.norm().clamp_min(1e-8)
                        print(json.dumps(dict(uncaptured_loss=float(uncaptured[0].detach()),
                                              capture_only_gradient_error=float(capture_error))), flush=True)
                        torch.testing.assert_close(loss, uncaptured[0], atol=1e-4, rtol=1e-4)
                        if not capture_error < .001:
                            raise RuntimeError("Graph replay differs from the same uncaptured arithmetic")
                        torch.cuda.set_rng_state(rng)
                        ref = imagined_loss(self.actor, self.critic, self.wm, self.geo,
                                            self.joints, self.mirror, batch, horizon, depth)
                        grads = torch.autograd.grad(ref[0], params)
                    actual = torch.cat([p.grad.flatten() for p in params])
                    expected = torch.cat([g.flatten() for g in grads])
                    relative = (actual-expected).norm()/expected.norm().clamp_min(1e-8)
                    print(json.dumps(dict(graph_check_loss=float(loss.detach()),
                                          eager_loss=float(ref[0].detach()),
                                          relative_gradient_error=float(relative))), flush=True)
                    torch.testing.assert_close(loss, ref[0], atol=1e-4, rtol=1e-4)
                    if not relative < .001:
                        raise RuntimeError("Captured actor gradient differs from eager reference")
                    self.check_graph = False
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite course imagination")
            if self.graph is None:
                loss.backward()
                if self.timing:
                    self.timing[2].record()
            if pair is not None:
                # The captured original backward has completed. Add both edited
                # branches before clipping and take exactly one optimizer step.
                from research_a.online.tri import actor_stream, mix_gradients, paired_metrics
                stream = self.graph.stream if self.graph is not None else None
                with actor_stream(stream), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    edited, gradients, trace, captured = self.edited_gradients(tri, pair, horizon)
                    loss, tri_stats = mix_gradients(
                        self.actor, loss, edited, tri_weight, len(pair.indices), gradients=gradients,
                    )
                    tri_stats["tri_graph_captured"] = captured
                    if self.actor.btp_head is not None:
                        trace = [(scan[:, :102], target, alive) for scan, target, alive in trace]
                    tri_stats.update(paired_metrics(trace))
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
        if self.timing:
            self.timing[3].record()
        if self.actor.recipe:
            for dest, source in zip(self.ema.buffers(), self.actor.buffers(), strict=True):
                dest.copy_(source)
            self.critic[0].update(features)
            features = features[:len(labels)]
        if self.use_critic_graph and labels.is_cuda and len(labels) % 4 == 0:
            from research_a.online.critic_graph import CriticGraph
            if self.critic_graph is None or self.critic_graph.features.shape != features.shape:
                self.critic_graph = CriticGraph(features, labels)
            value_loss = self.critic_graph.update(
                self.critic, self.critic_opt, features, labels, self.critic_epochs
            )
        else:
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
        times = {}
        if self.timing:
            self.timing[4].record()
            self.timing[4].synchronize()
            times["actor_depth_ms"] = sum(a.elapsed_time(b) for a, b in self.depth_events)
            for i, phase in enumerate(("actor_forward", "actor_backward", "actor_update", "critic_update")):
                times[phase + "_ms"] = self.timing[i].elapsed_time(self.timing[i+1])
        return {
            **times,
            "touchdown_event_fraction": event_rate.item(),
            **tri_stats,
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
    btp=None,
    m5_trace=None,
    physical_trace=None,
):
    if bool(config.get("btp")) != (btp is not None):
        raise ValueError("BTP evaluation requires the corresponding predictor")
    if fpm_online and not fpm_active and query_layout != "tgi":
        query_layout = "feet"
    outcomes = []
    for row in rows:
        specs = stage_specs(
            config.get("transfer_stage"), "validation", [row],
            box_layout=config.get("box_layout", "v1"), m5=config.get("m5", False), m6=config.get("m6",False),
        )
        atlas = TerrainCourse(specs, pit_floor=config.get("pit_floor", False))
        e = TerrainG1(
            len(atlas.specs) * repeats, config, atlas, max_steps=max_steps, seed=seed
        )
        geo = CourseGeometry(e.model, e.device, e.surface)
        reward_fn = e.feedback_reward or (TerrainReward(geo, e.joints) if actor.fused else None)
        sensor = None
        if actor_observation == "pstm":
            if pstm_backend == "gpu":
                sensor = GpuCourseDepth(
                    atlas, e.num_envs, e.device, replay_capacity=0,
                    representation=config.get("representation", "H"),
                    forward_stride=config.get("forward_stride", 1),
                    query_layout=query_layout, fpm_weights=fpm_weights,
                    command=geo.command, fpm_online=fpm_online, btp=btp,
                    truth_map=e.feedback_reward if config.get("scan_source") == "truth" else None,
                    mark_unknown=config.get("scan_source") == "pstm",
                )
                if fpm_online and fpm_active:
                    sensor.fpm_active.fill_(True)
            else:
                sensor = CourseDepth(atlas, e.num_envs, e.device, replay_capacity=0)
        history = e.qpos.new_zeros(e.num_envs, HISTORY, FRAME)
        motion = history.new_zeros(e.num_envs, 5, 10) if getattr(actor, "m8", False) else None
        lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
        active = torch.ones(e.num_envs, device=e.device, dtype=torch.bool)
        success, fall, exit_lane = (torch.zeros_like(active) for _ in range(3))
        far = e.qpos[:, 0].clone() - e.origins[:, 0]
        contacts = torch.zeros(e.num_envs, 2, device=e.device, dtype=torch.bool)
        landings = e.steps.clone()
        edge = e.steps.clone()
        coverage = far.new_zeros(len(far))
        approach = torch.zeros_like(landings)
        duration = torch.zeros_like(landings)
        speed_error = torch.zeros_like(coverage)
        end_x = far.clone()
        episode_return = torch.zeros_like(coverage)
        if getattr(e, "route", None) is not None:
            meter = btp_routes.WorkMeter(e)
            e.contact_observer = meter
            work = btp_routes.MechanicalWork(e.model, e.joints)
            joules = torch.zeros_like(coverage)
            outside = torch.zeros_like(coverage)
            start_x = far.clone()
            parked = e.qpos.clone()
            tracked = torch.zeros_like(duration)
            errors = torch.zeros_like(e.qpos[:, :3])
            achieved = torch.zeros_like(errors)
            requested = torch.zeros_like(errors)
        for tick in range(max_steps):
            raw = e.state()
            state = unpack(raw)
            prev = e.joints.from_controls(e.ctrl)
            history = torch.cat(
                (history[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]),
                1,
            )
            mask = e.steps[:, None] >= lag
            if getattr(e, "route", None) is not None:
                route = btp_routes.snapshot(e)
                command = btp_routes.command(state, route)
            else:
                command = geo.command(state)
            terrain = (
                sensor.observe(raw, e.steps, e.episode, tick, **({"command": command} if getattr(e, "route", None) is not None else {}))
                if sensor is not None
                else None
            )
            if terrain is None:
                terrain = geo.actor_features(state)
            if motion is not None:
                from research_a.online.m8 import push
                motion = push(motion, history[:, -1, 38:67], e.loads.mean(1).masked_fill(e.steps[:, None] == 0, 0))
                mean = actor.mean(history, mask, command, terrain, motion)
            else:
                mean = actor.mean(history, mask, command, terrain)
            following, target, failed, terminal = e.step(
                actor.transform(mean).clamp(-10, 10)
            )
            if physical_trace is not None:
                physical_trace(row, e, geo, raw, command, active, (following, target, failed, terminal))
            duration += active.long()
            if getattr(e, "route", None) is not None:
                _, lateral, speed, _ = btp_routes.path(following[:, :3], route, 1)
                if config.get("m5"):
                    mix, goal = btp_routes.maneuver(route)
                    use = active & ((mix >= .9999) | (route[:, 9] == 0))
                    nxt = unpack(following)
                    body = (nxt[1].mT @ nxt[3].unsqueeze(2)).squeeze(2)
                    velocity = torch.cat((body[:, :2], nxt[4][:, 2:3]), 1)
                    if m5_trace is not None:
                        m5_trace(row, following[:, :2] - e.origins[:, :2], command,
                                 velocity, active, mix)
                    tracked += use.long()
                    errors += (velocity-command).abs() * use[:, None]
                    requested += command.abs() * use[:, None]
                    achieved += velocity * command.sign() * use[:, None]
                    speed = torch.where(mix > 0, (state[1] @ torch.cat((command[:, :2], command[:, :1]*0), 1).unsqueeze(2))[:, 0, 0], speed)
                joules += meter.joules * active
                outside += lateral.abs() * active
            else:
                speed = geo.nominal[0]
            speed_error += torch.where(active, (following[:, 36] - speed).abs(), 0.)
            end_x = torch.where(active, following[:, 0] - e.origins[:, 0], end_x)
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
                reward_contacts = e.foot_forces[:, -1].norm(dim=-1) > 1.0 if actor.recipe else contacts
                reward, _ = reward_fn.score(
                    unpack(following), command, reward_contacts.float(), target, prev, forces
                )
                episode_return += active * reward
            struck &= active[:, None]
            on_course = (following[:, 0] - e.origins[:, 0] > 1.85)[:, None]
            approach += (struck & ~on_course).sum(1)
            struck &= on_course
            sole = geo.support_fraction(unpack(following))
            landings += struck.sum(1)
            edge += (struck & (sole < 0.75)).sum(1)
            coverage += (sole * struck).sum(1)
            active &= ~(failed | terminal)
            if getattr(e, "route", None) is not None:
                # Faster worlds may finish seconds before the rest of the batch.
                e.qpos.copy_(torch.where(active[:,None], e.qpos, parked))
                e.qvel.mul_(active[:,None])
                e.ctrl.copy_(torch.where(active[:,None], e.ctrl, e.joints.controls(e.joints.default)))
            if not active.any():
                break
        for i in range(e.num_envs):
            patch_id, cfg = atlas.specs[i % len(atlas.specs)]
            outcomes.append(
                dict(
                    **({"tgi_return": float(episode_return[i])} if reward_fn is not None else {}),
                    **(dict(mechanical_work_j=float(joules[i]),
                            cot=float(joules[i] / (work.weight * (end_x[i]-start_x[i]))) if success[i] else None,
                            mean_outside_m=float(outside[i] / duration[i].clamp_min(1)))
                       if getattr(e, "route", None) is not None else {}),
                    **(dict(task=btp_routes.MODES[int(route[i,9])], tracked_steps=int(tracked[i]),
                            body_mae=(errors[i]/tracked[i].clamp_min(1)).tolist(),
                            target_abs=(requested[i]/tracked[i].clamp_min(1)).tolist(),
                            signed_response=(achieved[i]/tracked[i].clamp_min(1)).tolist())
                       if config.get("m5") else {}),
                    patch=patch_id,
                    kind=cfg.kind,
                    difficulty=cfg.difficulty,
                    passed=bool(success[i]),
                    fell=bool(fall[i]),
                    exited=bool(exit_lane[i]),
                    farthest_m=float(far[i]),
                    end_x_m=float(end_x[i]),
                    duration_steps=int(duration[i]),
                    forward_speed_mae_mps=float(speed_error[i] / duration[i].clamp_min(1)),
                    approach_landings=int(approach[i]),
                    steps_with_load=int(landings[i]),
                    low_coverage_steps=int(edge[i]),
                    coverage_sum=float(coverage[i]),
                )
            )
    return outcomes


FORMAL_MIN_ENVS = 4096


def parse_training_args(argv=None):
    """Resolve the launch profile and checkpoint geometry before allocating GPU memory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--resume", action="store_true", help="Resume a continuous checkpoint into a new directory, using --rounds as the total")
    parser.add_argument("--from-scratch", action="store_true", help="Random initialization and continuous six-family curriculum")
    parser.add_argument("--tgi-cold", action="store_true",
                        help="Random-start TGI with running dynamics stats and imagination-only policy updates")
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, help="Parallel worlds (formal C requires at least 4096)")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--start-sampling", choices=("uniform", "audit", "mixed", "events"), default="uniform")
    parser.add_argument("--scan-span", type=float, default=.04)
    parser.add_argument("--scan-edge", type=float, default=.06)
    parser.add_argument("--scan-minimum", type=int, default=9)
    parser.add_argument("--scan-grad", choices=("none", "height", "fpm", "both"), default="none")
    parser.add_argument("--wm-encoding", choices=tuple(WIDTH))
    parser.add_argument("--wm-contact", choices=tuple(WIDTH))
    parser.add_argument("--reset-wm-terrain", action="store_true")
    parser.add_argument("--pit-floor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--depth-cache-frames", type=int, default=64)
    parser.add_argument("--record-depth-windows", action="store_true", help="Optional collection snapshots for debugging")
    parser.add_argument("--actor-batch", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=None)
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
    parser.add_argument("--train-rows", type=int, nargs="+", default=None)
    parser.add_argument("--variants", type=int, choices=(1, 2), default=None)
    parser.add_argument("--eval-rows", type=int, nargs="*", default=None)
    parser.add_argument("--episode-steps", type=int, default=1050)
    parser.add_argument("--save-every", type=int, default=500,
                        help="Snapshot interval. TGI cold saves weights and rolling latest here, "
                             "with numbered restart files at milestones and on exit.")
    parser.add_argument("--edge-reward", choices=["legacy", "hiking"])
    parser.add_argument("--edge-radius", type=float)
    parser.add_argument("--edge-weight", type=float)
    parser.add_argument("--rising-edge", action="store_true")
    parser.add_argument("--forward-stride", type=int, choices=(1, 2, 3))
    parser.add_argument("--correction-limit", type=float, choices=(1., 2., 3.))
    parser.add_argument("--terrain-adapter", action="store_true")
    parser.add_argument("--physical-ppo", action="store_true")
    parser.add_argument("--flat-only", action="store_true", help="Keep the continuous course at level zero")
    parser.add_argument("--landing-exploration-std", type=float, choices=(0.8, 1.6))
    parser.add_argument("--transfer-stage", choices=["B", "C", "D"])
    parser.add_argument("--box-layout", choices=["v1", "v2"],
                        help="Stage D boxes. Fresh continuous runs use staggered v2. Resume keeps saved geometry.")
    parser.add_argument("--protect-gait", action="store_true")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-repeats", type=int, default=None)
    parser.add_argument("--anticipate", action="store_true", help="Single Actor with multi-horizon support forecasts")
    parser.add_argument("--m8-init", help="M7.11 distilled five-frame Actor and frozen viability head")
    parser.add_argument("--m8-pilot", action="store_true", help="Local reduced-batch M8 integration run")
    parser.add_argument("--keep-history", action="store_true")
    parser.add_argument("--seed", type=int, default=108)
    parser.add_argument(
        "--compile-wm", action="store_true", help="Alias for --wm-backend compile"
    )
    parser.add_argument("--wm-motion", choices=("off", "relative", "transfer", "multi", "action", "feedback"),
                        help="Optional WM-only relative leg and load transfer losses")
    parser.add_argument("--wm-backend", choices=("eager", "compile", "cuda-graph"))
    parser.add_argument(
        "--actor-backend", choices=("eager", "compile", "cuda-graph")
    )
    parser.add_argument("--check-graph", action="store_true")
    parser.add_argument("--tri-weight", type=float,
                        help="Relative weight of paired terrain imagination, default 0 (off)")
    parser.add_argument("--tri-pairs", type=int,
                        help="Maximum replay starts for the two extra branches, default 32")
    parser.add_argument("--recovery-weight", type=float,
                        help="Actor-only discounted first-failure cost and survival gradient guard (default 0, off)")
    parser.add_argument("--margin-weight", type=float, help="P0 padded sole cost, zero disables")
    parser.add_argument("--touchdown-delay", type=int, help="P1 extra actor steps after risky contact")
    parser.add_argument("--actor-compiler", choices=("inductor", "aot_eager", "eager"),
                        help="Compiler for imagined_step under compile/cuda-graph (default: inductor).")
    parser.add_argument("--benchmark-only", action="store_true", help="Short throughput check without validation")
    parser.add_argument("--amp", choices=("none", "bf16"),
                        help="Use BF16 inside the terrain actor, critic and contact dynamics MLPs")
    parser.add_argument("--fpm-query-block", type=int, default=128,
                        help="Fixed predictor batch for collection and imagined terrain queries")
    parser.add_argument("--offline-eval", action="store_true",
                        help="Save numbered weights for separate validation, without in-loop evaluation or early stopping")
    parser.add_argument("--async-collect", action="store_true",
                        help="Stage transitions and publish after the current update")
    parser.add_argument("--async-after", type=int, default=1600,
                        help="Completed rounds before overlapping simulation and updates")
    parser.add_argument("--diagnose-wm", action="store_true",
                        help="On a failed update save its input and retry backward eagerly for diagnosis, then stop")
    parser.add_argument("--profile-phases", action="store_true")
    parser.add_argument("--profile-policy", action="store_true")
    parser.add_argument("--critic-graph", action="store_true")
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
    parser.add_argument("--recovery-starts", help="Fork a continuous checkpoint with its own recorded flat transfer states at local resets")
    parser.add_argument("--imag-noise", type=float, help="Gaussian action standard deviation inside model rollouts; explicit values can fork a resumed run")
    parser.add_argument("--lr-coef", type=float, default=.1)
    parser.add_argument("--representation", choices=("H", "HC", "HV", "HVA"), default="H")
    parser.add_argument("--scan-source", choices=("truth", "pstm"))
    parser.add_argument("--freeze-imagined-depth", action="store_true",
                        help="Stop new imagined exposures while retaining expiry and moving queries")
    parser.add_argument("--course-collision", choices=("indexed","nxn"), default=None)
    parser.add_argument("--unified-c", action="store_true", help="Gated PPO and validated imagination (default: formal)")
    parser.add_argument("--landing-backend", choices=("scene", "robot", "batched"),
                        help="Use full scene, cached G1 or batched device kinematics for flat landing checks")
    parser.add_argument("--cold-pilot", action="store_true",
                        help="Local TGI cold resume only, cap worlds at 512 and batches at 256")
    parser.add_argument("--c-profile", choices=("formal", "laptop"),
                        help="C training scale: formal (4096+) or laptop (default 64)")
    parser.add_argument("--vary-commands", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sensor-noise", action="store_true",
                        help="Perturb camera extrinsics, depth and gravity/gyro inputs")
    parser.add_argument("--physical-noise", type=float, default=.1)
    parser.add_argument("--support-replay", action="store_true",
                        help="Reserve up to 25%% of model and imagination starts for moving single support until gait unlock")
    parser.add_argument("--support-from", type=int, default=1,
                        help="First absolute round eligible for support replay")
    parser.add_argument("--eval-seed", type=int,
                        help="Hold evaluation starts fixed independently of the training seed")
    parser.add_argument("--ar-probability", type=float, default=.1)
    parser.add_argument("--symmetry-weight", type=float, default=2.)
    parser.add_argument("--imag-weight", type=float, default=.1)
    parser.add_argument("--max-kl", type=float, default=.05)
    parser.add_argument("--btp", action="store_true", help="Fresh TGI run with body trajectory and FPM windows")
    parser.add_argument("--m6",action="store_true")
    parser.add_argument("--hard-course", action="store_true",
                        help="M6 staged hard terrain and obstacle-zone replay")
    parser.add_argument("--m5", action="store_true")
    parser.add_argument("--btp-routes", action="store_true", help="Vary heading and speed with route-conditioned imagination")
    parser.add_argument("--work-weight", type=float, default=0., help="Penalty per joule divided by body weight")
    parser.add_argument("--btp-warm-weights", help="Continue active BTP weights with new optimizers and replay")
    preset = parser.parse_known_args(argv)[0]
    if preset.tgi_cold and not preset.resume:
        parser.set_defaults(from_scratch=True, imag_noise=.2, wm_contact="g1",
                            depth_cache_frames=24, course_collision="indexed")
    if preset.unified_c and not preset.resume:
        parser.set_defaults(physical_ppo=True, steps=32,
                            landing_exploration_std=1.6, imag_noise=.2, fpm_label_every=5,
                            depth_cache_frames=24, course_collision="indexed", profile_phases=True)
        if preset.c_profile == "laptop":
            parser.set_defaults(envs=64, batch=128, actor_batch=64, wm_updates=1)
        else:
            parser.set_defaults(landing_backend="batched",
                                wm_backend="compile" if preset.compile_wm else "cuda-graph")
    args = parser.parse_args(argv)
    if args.anticipate:
        if not args.m6 or args.m8_init or args.btp_warm_weights or args.actor_horizon != 32 or args.physical_ppo:
            parser.error("Anticipation needs a fresh M6 course, 32 imagined steps and no teacher")
        args.record_depth_windows = True
    if args.representation == "HC" and (not args.m5 or args.depth_cache_frames < 40):
        parser.error("HC requires --m5 and at least 40 depth cache frames")
    if args.hard_course and (not args.m6 or args.start_sampling != "uniform"):
        parser.error("--hard-course needs M6 with uniform base sampling")
    if args.m6 and not (args.m5 and args.from_scratch and args.tgi_cold and args.sensor_noise and args.representation=="HC"):
        parser.error("M6 needs continuous M5 HC training with sensor noise")
    if args.m5 and not args.btp_routes:
        parser.error("--m5 requires --btp-routes")
    if args.btp_routes and (not args.btp or args.tri_weight):
        parser.error("--btp-routes requires BTP with unedited physical replay")
    if not 0 <= args.work_weight < math.inf or (args.work_weight and not args.btp_routes):
        parser.error("--work-weight needs --btp-routes and a finite nonnegative value")
    if args.btp_warm_weights and (not args.btp or args.benchmark_only):
        parser.error("--btp-warm-weights needs a BTP training run")
    if args.btp and (not args.tgi_cold or args.resume or args.checkpoint is not None
                     or args.recovery_starts or args.fpm_weights or args.representation not in ("H", "HC")
                     or args.scan_source not in (None, "pstm") or args.freeze_imagined_depth):
        parser.error("--btp requires fresh --tgi-cold training with live H or HC PSTM and no imported weights")
    if args.unified_c and not args.resume:
        args.from_scratch = True
    continuous = args.from_scratch or args.resume
    explicit_rounds = args.rounds is not None
    if args.rounds is None:
        args.rounds = 10000 if continuous and not args.unified_c else 5000
    if args.train_rows is None:
        args.train_rows = [11] if continuous else list(range(12))
    if args.variants is None:
        args.variants = 1 if continuous else 2
    if args.eval_rows is None:
        args.eval_rows = [1, 3, 5, 7, 9] if continuous else list(range(10))
    if args.eval_every is None:
        args.eval_every = 500 if continuous else 250
    if args.eval_repeats is None:
        args.eval_repeats = 4 if continuous else 8
    restart = None
    if args.resume:
        if args.from_scratch or args.checkpoint is None:
            parser.error("--resume requires a continuous checkpoint")
        restart = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if restart.get("config", {}).get("btp"):
            parser.error("BTP runs start from scratch. Do not resume a BTP checkpoint.")
        if restart.get("weights_only"):
            parser.error("Evaluation weights cannot resume training. Use latest.pt, previous.pt, best.pt or models_N.pt.")
        if not restart.get("restart") or not restart["config"].get("continuous_course"):
            parser.error("Checkpoint lacks continuous training restart state")
        if not explicit_rounds and restart["config"].get("unified_c"):
            args.rounds = 5000
        if args.rounds <= restart["round"]:
            parser.error("--rounds must exceed the saved round")
        if args.unified_c and not restart["config"].get("unified_c"):
            parser.error("Cannot resume an old Actor into C. Start from random initialization.")
        if args.tgi_cold and not restart["config"].get("tgi_cold"):
            parser.error("TGI cold requires its own random-start checkpoint")
        if restart["config"].get("unified_c"):
            saved = restart["run"]
            # Earlier laptop pilots predate the profile field. Replay, camera
            # history and physical state all have a fixed world dimension.
            profile = saved.get("c_profile", "laptop" if saved["envs"] < FORMAL_MIN_ENVS else "formal")
            if args.c_profile is not None and args.c_profile != profile:
                parser.error("Cannot change C profile on resume. Start a fresh run for a different scale.")
            if args.envs is not None and args.envs != saved["envs"]:
                parser.error("Cannot change --envs on resume. The checkpoint stores one state per world.")
            args.c_profile = profile
        overrides = set()
        if args.wm_motion is not None:
            overrides.add("wm_motion")
        if args.cold_pilot:
            overrides.add("cold_pilot")
        overrides.update(k for k in ("margin_weight", "touchdown_delay", "recovery_weight", "tri_weight", "tri_pairs") if getattr(args, k) is not None)
        if args.actor_compiler is not None:
            overrides.add("actor_compiler")
        saved_layout = restart["run"].get("box_layout") or restart["config"].get("box_layout", "v1")
        if args.box_layout and args.box_layout != saved_layout:
            parser.error("Resume must keep the saved box layout because replay uses the original terrain")
        if restart["config"].get("tgi_cold") and args.amp is not None:
            # A paired fork may change MLP autocast without resetting FP32 state.
            overrides.add("amp")
        if restart["config"].get("unified_c"):
            # Old checkpoints predate the kinematics selector. Preserve their
            # original execution mode unless switching it explicitly.
            if args.landing_backend is not None:
                overrides.add("landing_backend")
            if args.wm_backend is not None or args.compile_wm:
                overrides.update(("wm_backend", "compile_wm"))
        for key in vars(args):
            if key in overrides:
                continue
            if key == "recovery_starts":
                continue
            if key == "imag_noise" and args.imag_noise is not None:
                continue
            if key not in ("checkpoint", "output", "rounds", "resume") and key in restart["run"]:
                setattr(args, key, restart["run"][key])
    args.actor_compiler = args.actor_compiler or "inductor"
    args.wm_motion = args.wm_motion or "off"
    if args.wm_motion != "off" and (not args.tgi_cold or args.freeze_wm):
        parser.error("--wm-motion requires a trainable --tgi-cold world model")
    new_cold = args.tgi_cold and not args.resume
    if args.tri_weight is None:
        args.tri_weight = 0.
    if args.tri_pairs is None:
        args.tri_pairs = 32
    if not 0 <= args.tri_weight < math.inf or args.tri_pairs < 1:
        parser.error("TRI requires finite nonnegative weight and positive pair count")
    if args.tri_weight and (not args.tgi_cold or args.freeze_imagined_depth
                            or args.scan_source not in (None, "pstm")):
        parser.error("TRI requires TGI cold and refreshed PSTM imagination")
    if args.recovery_weight is None:
        args.recovery_weight = 0.0
    if not 0 <= args.recovery_weight < math.inf:
        parser.error("--recovery-weight must be finite and nonnegative")
    if args.recovery_weight and not args.tgi_cold:
        parser.error("--recovery-weight requires --tgi-cold")
    if args.margin_weight is None:
        args.margin_weight = 2.0 if new_cold else 0.
    if args.touchdown_delay is None:
        args.touchdown_delay = 5 if new_cold else 0
    if not 0 <= args.margin_weight < math.inf or not 0 <= args.touchdown_delay < args.actor_horizon:
        parser.error("Use a finite nonnegative margin weight and a delay in [0, actor horizon)")
    if (args.margin_weight or args.touchdown_delay) and not args.tgi_cold:
        parser.error("Support margin and touchdown delay require TGI cold imagination")
    if args.from_scratch and not args.unified_c:
        args.box_layout = saved_layout if args.resume else (args.box_layout or "v2")
    args.amp = args.amp or "none"
    args.landing_backend = args.landing_backend or "scene"
    if args.support_replay and not args.tgi_cold:
        parser.error("Support replay requires TGI cold")
    if args.support_from < 1 or (args.support_from != 1 and not args.support_replay):
        parser.error("A delayed start requires --support-replay and a positive round")
    if args.eval_seed is None:
        args.eval_seed = args.seed + 3
    if args.envs is None:
        args.envs = FORMAL_MIN_ENVS
    if args.cold_pilot:
        if not (args.resume and args.tgi_cold) or args.benchmark_only:
            parser.error("--cold-pilot requires a TGI cold training restart")
        from research_a.online.course_restart import cold_pilot_state
        args.envs = min(args.envs, 512)
        args.batch = min(args.batch, 256)
        args.actor_batch = min(args.actor_batch, 256)
        args.fpm_batch = min(args.fpm_batch, 512)
        restart["restart"] = cold_pilot_state(
            restart["restart"], args.envs, args.depth_cache_frames
        )
    if args.sensor_noise and not args.tgi_cold:
        parser.error("Sensor noise requires TGI cold")
    if args.tgi_cold:
        if (args.physical_ppo or args.unified_c or args.keep_history or args.terrain_adapter
                or args.recovery_starts or args.freeze_wm or args.fpm_weights
                or args.start_sampling != "uniform" or (args.checkpoint and not args.resume)):
            parser.error("TGI cold uses a fresh single-frame Actor and imagination only")
        if not (args.benchmark_only or args.cold_pilot or args.m8_pilot) and args.envs < FORMAL_MIN_ENVS:
            parser.error("Formal TGI cold requires at least 4096 environments")
        if not 0 < args.physical_noise < math.inf:
            parser.error("Expected positive physical exploration noise")
    if args.unified_c:
        args.c_profile = args.c_profile or "formal"
        if args.c_profile != "laptop" and args.envs < FORMAL_MIN_ENVS:
            parser.error("Formal C requires --envs >= 4096. For laptop tests use --c-profile laptop.")
    elif args.c_profile is not None:
        parser.error("--c-profile requires --unified-c or a C checkpoint")
    return parser, args, restart


def main():
    parser, args, restart = parse_training_args()
    continuous = args.from_scratch or args.resume
    first_round = restart["round"] + 1 if restart is not None else 1
    save_requested = False
    if continuous:
        def request_save(signum, frame):
            nonlocal save_requested
            save_requested = True
        signal.signal(signal.SIGUSR1, request_save)
    if args.unified_c:
        print(json.dumps({"c_profile": args.c_profile, "envs": args.envs,
                          "transitions_per_window": args.envs * args.steps}), flush=True)
    recovery = restart["restart"].get("recovery_starts") if restart is not None else None
    if args.recovery_starts and (restart is None or recovery is not None):
        parser.error("Introduce a recovery bank once, when forking its source checkpoint")
    if args.imag_noise is not None and (not math.isfinite(args.imag_noise) or args.imag_noise <= 0):
        parser.error("--imag-noise must be finite and positive")
    if args.from_scratch:
        if (args.checkpoint and not args.resume) or args.fpm_weights or args.freeze_wm or args.protect_gait:
            parser.error("Random initialization excludes inherited weights and frozen modules")
        if args.transfer_stage not in (None, "D") or args.query_layout not in (None, "tgi"):
            parser.error("The continuous course targets D with TGI foot windows")
        args.transfer_stage = "D"
        args.keep_history = not args.tgi_cold
        checkpoint = dict(iteration=0, config=dict(
            stage="continuous", continuous_course=True, normalize=True, tgi_pose=True,
            course_collision=args.course_collision or (restart["config"].get("course_collision","nxn") if restart else "nxn"),
            record_versions=restart is None or "fpm_version" in restart["restart"]["replay"]["data"],
            checked_starts=restart is None or restart["config"].get("checked_starts",False),
            linear_actions=True, tgi_optim=True, tgi_recipe=True, tgi_feedback=True,
            force_head=True, contact_impulse=True, impact=True, wm_encoding="g1",
            wm_contact="legacy", scan_source="pstm", forward_stride=2, edge_reward="hiking",
            directed_reward=not args.tgi_cold, keep_history=args.keep_history, horizon=8, capacity=200,
        ))
    else:
        if args.checkpoint is None:
            parser.error("Supply a checkpoint or use --from-scratch")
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
    # Amortize compilation only for long staged imagination runs.
    fast = args.transfer_stage and not args.physical_ppo and args.rounds >= 500
    default_backend = "cuda-graph" if fast else "eager"
    args.actor_backend = args.actor_backend or default_backend
    args.wm_backend = args.wm_backend or ("compile" if args.compile_wm else default_backend)
    if args.actor_backend == "cuda-graph" and (
        args.actor_observation != "pstm" or args.pstm_backend != "gpu"
    ):
        parser.error("Actor CUDA Graph requires GPU PSTM")
    if not 8 <= args.actor_horizon <= 32 or (
        not (continuous and args.physical_ppo) and args.wm_warmup >= args.rounds
    ):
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
    args.wm_encoding = args.wm_encoding or checkpoint["config"].get("wm_encoding", "legacy")
    args.wm_contact = args.wm_contact or checkpoint["config"].get("wm_contact", "legacy")
    if args.reset_wm_terrain and (not tgi or args.freeze_wm):
        parser.error("WM terrain migration requires trainable TGI dynamics")
    config = dict(checkpoint["config"], wm_encoding=args.wm_encoding, wm_contact=args.wm_contact, pit_floor=args.pit_floor, tgi_feedback=tgi, tgi_recipe=tgi, scan_source=args.scan_source, lr_coef=args.lr_coef)
    if args.tgi_cold:
        config.update(tgi_cold=True, action_noise=args.physical_noise, wm_objective="successor")
    if args.wm_motion in ("action", "feedback") and (args.amp != "none" or not args.btp or config.get("wm_multi_support")):
        parser.error("Action-conditioned support requires BTP, FP32 and a head-free WM")
    if args.wm_motion == "multi":
        if args.amp != "none" or not args.btp:
            parser.error("Multi-support requires BTP and --amp none")
        config["wm_multi_support"] = True
    if args.flat_only:
        if not continuous:
            parser.error("--flat-only requires continuous training")
        config["flat_only"] = True
    if args.unified_c:
        if not (args.from_scratch and args.physical_ppo and tgi and args.scan_source == "pstm"
                and args.actor_backend == "eager" and not args.flat_only and not args.terrain_adapter
                and args.start_sampling == "uniform" and args.representation == "H"
                and not args.freeze_wm and not recovery and args.actor_horizon == 32
                and not args.freeze_imagined_depth and not args.offline_eval):
            parser.error("C requires a fresh continuous H/PSTM Actor with eager PPO and adaptive validation")
        if (not 0 <= args.ar_probability <= 1 or not 0 < args.physical_noise < math.inf
                or not 0 < args.max_kl < math.inf or not 0 <= args.imag_weight < math.inf
                or not 0 <= args.symmetry_weight < math.inf or args.steps * args.envs < 4):
            parser.error("Invalid C exploration, loss or KL parameters")
        args.eval_rows = []
        args.fixed_actor_horizon = False
        args.critic_epochs = 1
        config.update(unified_c=True, action_noise=args.physical_noise, vary_commands=args.vary_commands)
    if args.landing_exploration_std is not None and not (continuous and args.physical_ppo and (args.flat_only or args.unified_c)):
        parser.error("Landing exploration requires continuous flat physical PPO")
    if args.imag_noise is not None:
        config["imag_noise"] = args.imag_noise
    if min(args.eval_every, args.eval_repeats) < 1:
        parser.error("Evaluation interval and repeats must be positive")
    if args.check_graph and (not args.benchmark_only or args.actor_backend != "cuda-graph" or args.physical_ppo or args.rounds < args.wm_warmup+4):
        parser.error("Graph parity requires a captured benchmark with at least four actor updates")
    if args.benchmark_only:
        if args.rounds > 100:
            parser.error("Use validation for formal training")
        args.eval_rows = []
    if args.fpm_query_block < 1:
        parser.error("--fpm-query-block must be positive")
    if args.amp == "bf16" and (not tgi or not checkpoint["config"].get("contact_impulse")
                               or args.physical_ppo or not torch.cuda.is_bf16_supported()):
        parser.error("BF16 requires a supported GPU and TGI contact dynamics")
    if args.offline_eval:
        args.eval_rows = []
    if args.async_collect and (not tgi or args.physical_ppo
                               or args.async_after < 0 or args.start_sampling != "uniform"
                               or args.pstm_backend != "gpu" or args.actor_observation != "pstm"):
        parser.error("Async collection requires uniform TGI imagination with GPU scans and nonnegative --async-after")
    if args.transfer_stage and (not tgi or (not args.eval_rows and not (args.benchmark_only or args.offline_eval or args.unified_c))):
        parser.error("Transfer stages require TGI and validation rows")
    if args.physical_ppo and (not args.transfer_stage or (args.steps or 0) > 200 or not checkpoint["config"].get("linear_actions")):
        parser.error("Physical PPO requires staged linear actions and at most 200 steps")
    if args.protect_gait and not tgi:
        parser.error("Gait protection requires TGI")
    if args.rising_edge and not args.transfer_stage:
        parser.error("Rising edge reward requires directed courses")
    for name, default in (("edge_reward", "legacy"), ("edge_radius", .05), ("edge_weight", 4.)):
        value = getattr(args, name)
        config[name] = config.get(name, default) if value is None else value
    if config["edge_reward"] == "hiking" and not tgi:
        parser.error("Hiking edge reward requires TGI terrain feedback")
    if args.representation != "H" and (not args.from_scratch or args.terrain_adapter or args.scan_source != "pstm"):
        parser.error("Representation ablations require the unified from-scratch camera actor")
    if args.btp:
        config["btp"] = True
        if args.btp_routes:
            config.update(m6=args.m6, hard_course=args.hard_course, m5=args.m5, btp_routes=True, work_weight=args.work_weight)
    config["representation"] = args.representation
    config["rising_edge"] = args.rising_edge
    config.update(margin_weight=args.margin_weight, touchdown_delay=args.touchdown_delay,
                  recovery_weight=args.recovery_weight, tri_weight=args.tri_weight,
                  tri_pairs=args.tri_pairs)
    config["forward_stride"] = args.forward_stride or config.get("forward_stride", 1)
    config["correction_limit"] = args.correction_limit or config.get("correction_limit", 1.)
    config["terrain_adapter"] = args.terrain_adapter or checkpoint["config"].get("terrain_adapter", False)
    if config["terrain_adapter"] and not (args.from_scratch or (args.transfer_stage and args.protect_gait)):
        parser.error("Adapter requires staged training with --protect-gait")
    config["transfer_stage"] = args.transfer_stage
    if args.box_layout and args.transfer_stage != "D":
        parser.error("--box-layout applies only to stage D")
    args.box_layout = args.box_layout or config.get("box_layout", "v1")
    config["box_layout"] = args.box_layout
    if args.anticipate:
        config["anticipate"] = True
    if args.m8_pilot and not args.m8_init:
        parser.error("--m8-pilot requires --m8-init")
    if args.m8_init:
        if not (args.m6 and args.btp_warm_weights and args.offline_eval and args.btp_routes and args.actor_horizon==32):
            parser.error("M8 requires M6 weight transfer, routes, 32 steps, and offline evaluation")
        config["m8"] = True
    config["keep_history"] = args.keep_history or checkpoint["config"].get("keep_history", False)
    if config["keep_history"] and not tgi:
        parser.error("--keep-history requires TGI")
    course_source = "run" in checkpoint and "ema" in checkpoint
    iteration = (
        checkpoint["run"]["initial_iteration"]
        if course_source
        else checkpoint["iteration"]
    )
    if not args.from_scratch and (config.get("stage") != "E6" or iteration != 5000):
        parser.error("Use E6 5k or a terrain checkpoint derived from E6 5k")
    if args.fpm_online and not config.get("force_head"):
        parser.error("Online FPM requires per-foot 3D force sensors")
    args.output.mkdir(parents=True, exist_ok=False)
    run = {
        **vars(args),
        "tiered_checkpoints": args.tgi_cold,
        "checkpoint_policy": "5000-last-two" if args.tgi_cold else "all",
        "first_round": first_round,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "output": str(args.output),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        "initial_iteration": iteration,
        "source_course_round": checkpoint["round"] if course_source else None,
        "history": HISTORY,
        "architecture": "Unified C gated five-frame actor" if args.unified_c else "Random G1 contact dynamics and joint actor" if args.from_scratch else "E6 contact world model with differentiable imagination",
        "world_model_observation": "truth",
        "finish_m": FINISH,
    }
    specs = stage_specs(
        args.transfer_stage, "train", args.train_rows, args.variants, box_layout=args.box_layout, m5=args.m5, m6=args.m6
    )
    if args.tgi_cold:
        if args.btp:
            run["checkpoint_policy"] = "evaluation-weights-only"
        run.update(architecture="Random G1 TGI imagination only", actor_history=1,
                   wm_objective="successor", replay_history=HISTORY)
    if args.from_scratch:
        from research_a.online.continuous_course import expand_specs
        run["box_center_first"] = (
            restart["run"].get("box_center_first", False) if restart else args.box_layout == "v2"
        )
        specs = expand_specs(specs, center_first=run["box_center_first"])
    if args.recovery_starts:
        bank_path = Path(args.recovery_starts)
        bank = torch.load(bank_path, weights_only=True, map_location="cpu")
        if bank["manifest"]["parent_sha256"] != run["checkpoint_sha256"]:
            parser.error("Recovery starts must come from the policy checkpoint being forked")
        recovery = {"bank": bank, "used": 0}
        run["recovery_bank_sha256"] = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    elif recovery is not None:
        run["recovery_bank_sha256"] = restart["run"]["recovery_bank_sha256"]
    atlas = TerrainCourse(specs, pit_floor=args.pit_floor)
    root = Path(__file__).resolve().parents[2]
    tracked_sources = [Path(__file__).resolve(), *sorted((root / "src" / "research_a").rglob("*.py"))]
    if args.unified_c:
        tracked_sources += [Path(__file__).with_name(name + ".py") for name in (
            "unified_validation", "evaluate_flat_pilot", "probe_flat_exploration",
            "evaluate_pstm_holdout", "audit_replay_gait", "audit_recovery_steps")]
    digest = hashlib.sha256()
    for source in tracked_sources:
        digest.update(str(source.relative_to(root)).encode())
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    run["training_source_sha256"] = digest.hexdigest()
    run["overlap_phase"] = "policy" if args.async_collect else None
    run["replay_geometry"] = atlas.replay_geometry()
    warm = None
    prior_transitions = 0
    if args.btp_warm_weights:
        from research_a.online import btp_warm
        warm, prior = btp_warm.read_weights(args.btp_warm_weights, run)
        if args.m8_init:
            from research_a.online.m8 import Viability
            init = torch.load(args.m8_init, map_location="cpu", weights_only=True)
            if not warm["config"].get("m8"):
                if warm["round"] != 16000:
                    parser.error("Use M6 Hard 16000 or a trained M8 checkpoint")
                warm["actor"] = warm["ema"] = init["actor"]
            run.update(motion_history=5, m8_recovery_weight=.05, m8_sha256=hashlib.sha256(Path(args.m8_init).read_bytes()).hexdigest())
        first_round = warm["round"] + 1
        prior_transitions = prior["transitions"]
        run.update(first_round=first_round, source_course_round=warm["round"],
                   architecture="BTP weight continuation with fresh replay and optimizers",
                   checkpoint_sha256=hashlib.sha256(Path(args.btp_warm_weights).read_bytes()).hexdigest())
    if restart is not None and restart["run"]["replay_geometry"] != run["replay_geometry"]:
        parser.error("Resume requires the original scene and calibration")
    (args.output / "config.json").write_text(json.dumps(run, indent=2) + "\n")
    env = TerrainG1(
        args.envs,
        config,
        atlas,
        max_steps=args.episode_steps,
        training=True,
        seed=args.seed,
    )
    print(json.dumps(dict(physics_step_graph=env.sim.step_graph is not None,
                          wm_backend=args.wm_backend, actor_backend=args.actor_backend,
                          actor_compiler=args.actor_compiler, amp=args.amp)), flush=True)
    if warm is not None:
        btp_warm.restore_course(env, prior)
    if tgi and checkpoint.get("course_sampler") is not None:
        saved = checkpoint["course_sampler"]
        same_floor = checkpoint["config"].get("pit_floor", False) == args.pit_floor
        if same_floor and ("current" in saved) == bool(args.transfer_stage) and saved["tiles"] == [name for name, _ in atlas.specs]:
            if args.transfer_stage:
                env.curriculum.current.copy_(saved["current"])
            env.curriculum.count.copy_(saved["count"])
            env.curriculum.outcomes.copy_(saved["outcomes"])
    geo = CourseGeometry(env.model, env.device, env.surface)
    geo.configure_world(config, atlas)
    if tgi and not args.transfer_stage:
        def travel_command(state):
            yaw = torch.atan2(state[1][:, 1, 0], state[1][:, 0, 0])
            error = env.travel_heading - yaw
            return torch.stack((torch.full_like(yaw, .45), torch.zeros_like(yaw),
                                torch.atan2(error.sin(), error.cos()).clamp(-1, 1)), 1)
        geo.command = travel_command
    geo.reward = env.feedback_reward or TerrainReward(geo, env.joints)
    geo.reward.margin_weight = args.margin_weight
    geo.reward.touchdown_delay = args.touchdown_delay
    geo.reward.recovery_weight = args.recovery_weight
    if args.btp_routes:
        geo.work_weight = args.work_weight
        geo.work = btp_routes.MechanicalWork(env.model, env.joints)
    if args.from_scratch:
        config.update(course_fused_actor=True, course_legacy_skip=False)
        actor = StepActor(config).to(env.device)
    else:
        weights = dict(checkpoint["ema"] if course_source else checkpoint["policy"]["ema"])
        keep_skip = "terrain_residual.weight" in weights and not args.reset_terrain_heads and not tgi
        config = dict(config, course_fused_actor=True, course_legacy_skip=keep_skip)
        actor = StepActor(config).to(env.device)
        old = weights["net.0.weight"]
        width = 102 if tgi else 70
        proprio_width = actor.net[0].in_features - width
        if tgi and checkpoint["config"].get("tgi_recipe") and config["keep_history"] != checkpoint["config"].get("keep_history", False):
            parser.error("Start history-preserving migration from E6")
        if tgi and old.shape[1] == HISTORY * (FRAME + 1) + 3:
            weights = migrate_e6(weights, actor)
        elif tgi and not checkpoint["config"].get("tgi_recipe"):
            if config["keep_history"]:
                parser.error("Start history-preserving migration from proprioceptive E6")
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
    if args.protect_gait:
        protect_gait(actor)
    model = new_model(env.device, config)
    if not args.from_scratch:
        load_world(model, config, checkpoint, reset_terrain=args.reset_wm_terrain)
    wm_opts = tgi_optimizers(model, "world", args.wm_lr)
    if args.amp == "bf16":
        actor.net = BFloatMLP(*actor.net)
        if actor.adapt is not None:
            actor.adapt = BFloatMLP(*actor.adapt)
        model.net = BFloatMLP(*model.net)
    if args.m8_init:
        geo.m8_value = Viability().to(env.device).eval().requires_grad_(False)
        geo.m8_value.load_state_dict(init["viability"])
    actor.sensor_noise = args.sensor_noise
    policy = Imagination(actor, model, geo, env.joints, args)
    if args.amp == "bf16":
        policy.critic = BFloatMLP(*policy.critic)
    if course_source and bool(checkpoint["config"].get("tgi_recipe")) == tgi and source_tgi == tgi and checkpoint["config"].get("course_fused_actor") and not args.reset_terrain_heads:
        policy.critic.load_state_dict(checkpoint["critic"])
    depth = None
    ppo = None
    if args.unified_c:
        # Validation scripts are also standalone entry points using sibling imports.
        if __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        from unified_validation import validate
        from research_a.online.unified_ppo import UnifiedPPO
        ppo = UnifiedPPO(policy, args)
    elif args.physical_ppo:
        ppo = PhysicalPPO(policy, args.actor_lr, epochs=1 if continuous else None)
    btp = body_trainer = None
    if args.btp:
        from research_a.online.btp import BodyTrajectory, BodyTrainer
        btp = BodyTrajectory().to(env.device)
        body_trainer = BodyTrainer(btp, args.seed + 615)
    if args.actor_observation == "pstm":
        if args.pstm_backend == "gpu":
            depth = GpuCourseDepth(
                atlas,
                args.envs,
                env.device,
                actor_batch=args.actor_batch,
                forward_stride=config.get("forward_stride", 1),
                cache_frames=args.depth_cache_frames,
                query_block=args.fpm_query_block,
                refresh_imagination=not args.freeze_imagined_depth,
                representation=args.representation,
                scan_grad=args.scan_grad,
                horizon=args.actor_horizon, query_layout=args.query_layout, fpm_weights=fpm_weights, command=geo.command,
                fpm_online=args.fpm_online, btp=btp,
                truth_map=geo.reward if tgi and args.scan_source == "truth" else None,
                mark_unknown=tgi and args.scan_source == "pstm",
            )
        else:
            depth = CourseDepth(atlas, args.envs, env.device)
    if args.start_sampling != "uniform":
        if not tgi or args.scan_source != "pstm":
            parser.error("Start diagnostics require TGI PSTM")
        depth.scan_thresholds = dict(span=args.scan_span, edge=args.scan_edge, minimum=args.scan_minimum)
        depth.fpm_version = -1
    if depth is not None:
        depth.record_windows = args.record_depth_windows
        depth.feedback_scan = args.wm_motion == "feedback"
    if args.sensor_noise:
        if not isinstance(depth, GpuCourseDepth) or depth.truth_map is not None:
            parser.error("Sensor noise requires GPU camera PSTM")
        depth.enable_noise(args.envs, args.seed + 3021)
        depth.m6 = args.m6
    collector = Collector(env, actor, seed=args.seed + 1, course=geo, depth=depth)
    if args.unified_c:
        collector.mirror = policy.mirror
    if args.landing_exploration_std is not None:
        from research_a.online.landing_exploration import LandingExploration
        collector.landing_exploration = LandingExploration(
            env, args.seed + 11, args.landing_exploration_std, args.ar_probability,
            backend=args.landing_backend,
        )
    rng = torch.Generator(device=env.device).manual_seed(args.seed + 2)
    fpm_trainer = OnlineFootholdTrainer(depth.predictor) if args.fpm_online else None
    fpm_offset = checkpoint["fpm_round"] if source_online and not args.fpm_weights else 0
    if fpm_trainer and source_online and not args.fpm_weights:
        fpm_trainer.optimizer.load_state_dict(checkpoint["fpm_optimizer"])
    if warm is not None:
        btp_warm.restore_networks(warm, model, policy, depth)
    fpm_active = warm is not None or not args.unified_c and (args.fpm_bootstrap == 0 or fpm_offset > args.fpm_bootstrap)
    if fpm_trainer:
        depth.fpm_active.fill_(fpm_active)
        fpm_weights = depth.predictor.state_dict()
    start_rng = torch.Generator(device=env.device).manual_seed(args.seed + 7)
    command_rng = torch.Generator(device=env.device).manual_seed(args.seed + 6)
    fpm_rng = torch.Generator(device=env.device).manual_seed(args.seed + 4)

    wm_graph = args.wm_backend == "cuda-graph"
    wm_loss = training_losses
    if args.tgi_cold:
        from functools import partial
        from research_a.online.tgi_cold import update_scales
        short_motion = "transfer" if args.wm_motion in ("action", "feedback") else args.wm_motion
        wm_loss = partial(training_losses, error_target="successor", motion=short_motion)
    long_support = None
    if args.wm_motion in ("action", "feedback"):
        from research_a.online.action_support import ActionSupport, sequence
        if args.wm_motion == "feedback":
            from research_a.online.feedback_support import FeedbackSupport
            long_support = FeedbackSupport(model, geo, policy.ema, env.joints,
                                           graph=wm_graph, compile_block=wm_graph)
        else:
            long_support = ActionSupport(model, geo, graph=wm_graph, compile_block=wm_graph)
    eager_wm_loss = wm_loss
    if args.wm_motion != "off":
        from research_a.online.contact_objective import replay_prefix
    if args.wm_backend != "eager":
        wm_loss = torch.compile(
            wm_loss,
            fullgraph=True,
            dynamic=False,
            mode="reduce-overhead" if wm_graph else "default",
        )

    if args.eval_rows and restart is None and not args.from_scratch:
        (args.output / "before.json").write_text(
            json.dumps(
                evaluate(
                    policy.ema,
                    config,
                    args.eval_rows,
                    args.episode_steps,
                    args.eval_seed,
                    actor_observation=args.actor_observation,
                    pstm_backend=args.pstm_backend, query_layout=args.query_layout, fpm_weights=fpm_weights,
                    fpm_online=args.fpm_online, fpm_active=fpm_active,
                ),
                indent=2,
            )
            + "\n"
        )
    if tgi:
        depth.record_versions = config.get("record_versions", False)
        depth.fpm_version = fpm_offset if fpm_active else -1
        if warm is not None:
            depth.fpm_version = warm["round"]
            collector.collect(collector.replay.capacity, policy_version=prior["actor_updates"], update_norm=False)
            print(json.dumps(dict(btp_warm_round=warm["round"], replay_steps=collector.replay.count,
                                  restored_networks=6, prior_transitions=prior_transitions)), flush=True)
        elif restart is None:
            collector.collect(64, update_norm=True)
        if args.from_scratch and restart is None and warm is None:
            contacts = collector.replay.data["fpm_contact"][:collector.replay.count]
            touched = contacts.any(dim=(0,2))
            print(json.dumps(dict(priming_worlds_with_contact=int(touched.sum()),
                                  priming_worlds=len(touched))), flush=True)
            if not touched.all():
                raise RuntimeError("Missing foot contact during initial physics collection")
            from research_a.online.dynamics import calibrate
            sample = collector.replay.sample(args.batch, generator=rng)
            if sample is None:
                raise RuntimeError("No complete first-party calibration windows")
            if args.tgi_cold:
                update_scales(model, geo, collector.replay, collector.replay.count)
            else:
                calibrate(model, geo, sample)
        if args.reset_wm_terrain:
            calibration_rng = torch.Generator(device=env.device).manual_seed(args.seed + 5)
            sample = collector.replay.sample(args.batch, generator=calibration_rng)
            if sample is None:
                raise RuntimeError("No complete calibration windows")
            fit_terrain(model, geo, sample)
    from research_a.online import course_restart
    generators = dict(batch=rng, starts=start_rng, commands=command_rng, fpm=fpm_rng,
                      env=env.rng, collector=collector.generator)
    if args.sensor_noise:
        generators["imu"] = depth.imu_rng
    obstacle_replay = None
    if args.hard_course:
        from research_a.online.m6_curriculum import ObstacleReplay
        obstacle_replay = ObstacleReplay(collector.replay, env)
    wm_updates, actor_updates = 0, 0
    progress = {}
    if warm is not None:
        wm_updates, actor_updates = prior["wm_updates"], prior["actor_updates"]
        if bool(warm["config"].get("btp_routes")) == args.btp_routes and not args.m6:
            progress = dict(warm["progress"], stop=None)
        warm = None
    if restart is not None:
        wm_updates, actor_updates = course_restart.resume(
            restart, collector, policy, fpm_trainer, wm_opts, generators)
        if ppo is not None:
            ppo.optimizer.load_state_dict(restart["ppo_optimizer"])
        progress = restart["progress"]
        if not args.unified_c and progress and len(progress.get("peak", [])) != 13:
            # A legacy three-metric screen cannot seed the continuous plateau window.
            progress = {}
        elif progress.get("stop"):
            progress = dict(progress, stop=None, last=first_round-1)
        restart = None
    if recovery is not None:
        from research_a.online.recovery_starts import RecoveryStarts
        env.recovery_starts = RecoveryStarts(recovery["bank"], env, args.seed, recovery["used"])
    torch.cuda.synchronize()
    tri = None
    if args.tri_weight:
        from research_a.online.tri import Recombination
        tri = Recombination(env, geo, depth, config, min(args.tri_pairs, args.actor_batch))
        run["tri_scene_sha256"] = tri.digest
        (args.output / "config.json").write_text(json.dumps(run, indent=2) + "\n")
    initial_transitions = prior_transitions + collector.replay.count * args.envs
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    device_peak = 0
    pipeline = Overlap(collector, policy.ema) if args.async_collect else nullcontext()
    with pipeline as pending, (args.output / "metrics.jsonl").open("w", buffering=1) as log:
        for iteration in range(first_round, args.rounds + 1):
            phase_start = perf_counter()
            if fpm_trainer:
                fpm_round = fpm_offset + iteration
                fpm_active = env.curriculum.fpm_ready if args.unified_c else fpm_round > args.fpm_bootstrap
                depth.fpm_active.fill_(fpm_active)
                depth.fpm_version = fpm_round - 1 if fpm_active else -1
            step_count = args.steps or (2 + (iteration % 2 == 0))
            if tgi:
                age = fpm_offset + iteration - 1
                decay = .55 + .45 * math.cos(math.pi * min(age / 100000, 1.))
                muon = 4 - 3 * min(age / 1700, 1.)
                rates = (args.wm_lr, args.wm_lr, args.critic_lr) if args.unified_c else (
                    args.wm_lr, args.wm_lr, args.actor_lr * muon, args.actor_lr, args.critic_lr)
                for opt, rate in zip((*wm_opts, *policy.actor_opts, policy.critic_opt), rates, strict=True):
                    for group in opt.param_groups:
                        group["lr"] = rate * decay
            overlapping = False
            staged_camera = pending is not None and args.scan_source == "pstm"
            prepared = None
            pair = None
            if pending:
                # No simulator work during first-time graph capture.
                ready = args.actor_backend != "cuda-graph" or (
                    policy.graph is not None and policy.graph.graph is not None)
                overlapping = iteration > args.async_after and ready and actor_updates >= 4
                if not overlapping and not staged_camera:
                    pending.start(step_count, actor_updates, overlapping)
            else:
                stats = ppo.collect(collector, step_count, actor_updates) if ppo else collector.collect(
                    step_count, policy_version=actor_updates, update_norm=tgi
                )
            if args.profile_phases:
                torch.cuda.current_stream().synchronize()
                collected = perf_counter()
            losses = []
            multi_counts = []
            support_loss = feedback_metrics = None
            sampler = collector.replay
            if obstacle_replay is not None and env.curriculum.unlocked:
                sampler = obstacle_replay
            if args.support_replay and iteration >= args.support_from and not env.curriculum.unlocked:
                from research_a.online.tgi_cold import SupportReplay
                sampler = SupportReplay(collector.replay)
            for _ in range(0 if args.freeze_wm or (ppo and not continuous) else args.wm_updates):
                batch = sampler.sample(args.batch, generator=rng)
                if batch is None:
                    break
                if args.wm_motion != "off":
                    batch["load_prefix"] = replay_prefix(collector.replay, batch)
                if args.wm_motion == "multi":
                    from research_a.online.multisupport import future_labels
                    batch.update(future_labels(collector.replay, batch))
                    multi_counts.append((batch["future_event"].sum((1,2)) >= 2).float().mean())
                auxiliary = None
                # One long rollout on the final WM minibatch of every fourth round.
                if long_support is not None and iteration % 4 == 0 and len(losses) + 1 == args.wm_updates:
                    seq = sequence(collector.replay, batch)
                    if args.wm_motion == "feedback":
                        support_loss, feedback_metrics = long_support.compute_feedback(seq, batch)
                    else:
                        support_loss = long_support.compute(seq)
                    multi_counts.append(seq[-1])
                    auxiliary = long_support
                try:
                    losses.append(update(model, geo, wm_opts, batch, loss_fn=wm_loss,
                                         cuda_graph=wm_graph, auxiliary=auxiliary))
                except (RuntimeError, FloatingPointError):
                    if args.diagnose_wm:
                        gradients = {k: int((~p.grad.isfinite()).sum()) for k, p in model.named_parameters()
                                     if p.grad is not None}
                        print(dict(iteration=iteration, wm_updates=wm_updates, nonfinite=gradients), flush=True)
                        torch.save(dict(model=model.state_dict(), batch=batch, config=config, run=run),
                                   args.output / "failed_wm.pt")
                        model.zero_grad(set_to_none=True)
                        with torch.autograd.detect_anomaly():
                            debug_loss = eager_wm_loss(model, geo, batch)[0]
                            debug_loss.backward()
                            norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                            print(dict(eager_loss=debug_loss.item(), eager_norm=norm.item()), flush=True)
                    raise
                wm_updates += 1
            row = dict(
                round=iteration,
                transitions=collector.replay.count * args.envs,
                wm_updates=wm_updates,
                actor_updates=actor_updates,
                overlapping=overlapping,
            )
            if args.profile_phases:
                torch.cuda.current_stream().synchronize()
                modeled = perf_counter()
                row.update(collect_s=collected - phase_start, wm_s=modeled - collected)
            if losses:
                row.update(
                    zip(
                        ("wm_loss", "successor_mse" if args.tgi_cold else "delta_mse", "contact_bce", "wm_grad"),
                        torch.stack(losses).mean(0).tolist(),
                        strict=True,
                    )
                )
            if support_loss is not None:
                row["action_support_loss"] = support_loss.item()
            if feedback_metrics is not None:
                names = ("feedback_state", "feedback_action", "feedback_support")
                row.update(zip(names, feedback_metrics.tolist(), strict=True))
            if multi_counts:
                row["multi_support_fraction"] = torch.stack(multi_counts).mean().item()
            if args.support_replay:
                for is_policy, name, size in ((True, "actor", args.actor_batch), (False, "wm", args.batch)):
                    available = 0 if not hasattr(sampler, "pools") else len(sampler.pools[is_policy][0])
                    row[name + "_support_pool"] = available
                    row[name + "_support_draws"] = min(available, size // 4)
            if staged_camera:
                # Snapshot only the causal exposure prefix. FPM queries happen
                # after the update, using the current training predictor.
                if (losses or args.freeze_wm) and iteration > args.wm_warmup:
                    starts = sampler.sample(args.actor_batch, generator=start_rng, starts_only=True)
                    assign_imagination_command(starts, command_rng)
                    prepared = (starts, depth.branch(collector.replay, starts, pending_steps=step_count))
                    if tri is not None:
                        pair = tri.prepare(collector.replay, starts, prepared[1])
                pending.start(step_count, actor_updates, overlapping)
            elif overlapping:
                # Actor and FPM still have their pre-update weights. Keep simulation
                # outside the compiled world backward, then overlap it with policy work.
                pending.start(step_count, actor_updates, True)
            if body_trainer is not None:
                row.update(body_trainer.update(collector.replay, args.fpm_batch))
            if fpm_trainer:
                row["fpm_active"] = fpm_active
                row["collection_fpm_version"] = depth.fpm_version
                if min(collector.replay.count, collector.replay.capacity) > 100:
                    if (fpm_trainer.starts is None or (fpm_round - 1) % args.fpm_label_every == 0
                            or (args.unified_c and not (fpm_trainer.starts >= collector.replay.oldest).any())):
                        fpm_trainer.refresh(collector.replay, geo)
                    fpm_loss = fpm_trainer.update(
                        collector.replay, args.fpm_batch, args.fpm_steps, fpm_rng
                    )
                    if fpm_loss is not None:
                        row["fpm_loss"] = fpm_loss.item()
                row["imagination_fpm_version"] = (fpm_round if "fpm_loss" in row else depth.fpm_version) if fpm_active else -1
            if args.profile_phases:
                torch.cuda.current_stream().synchronize()
                predicted = perf_counter()
                row["fpm_and_logging_s"] = predicted - modeled
            if ppo and (continuous or iteration > args.wm_warmup):
                row.update(ppo.update_window(collector, start_rng) if args.unified_c else ppo.update(collector.replay))
                actor_updates += 1
                row["actor_updates"] = actor_updates
            elif not ppo and (losses or args.freeze_wm) and iteration > args.wm_warmup:
                if prepared is not None:
                    starts, prepared = prepared
                elif args.start_sampling == "uniform":
                    starts = sampler.sample(
                        args.actor_batch, generator=start_rng, starts_only=True
                    )
                    if tgi:
                        assign_imagination_command(starts, command_rng)
                else:
                    starts, sampling = sample_starts(
                        collector.replay, depth, args.actor_batch, start_rng, command_rng,
                        mixed=args.start_sampling in ("mixed", "events"),
                        event_geo=geo if args.start_sampling == "events" else None,
                    )
                    row.update(sampling)
                if args.transfer_stage and not args.tgi_cold:
                    starts["imagination_command"] = starts["command"][:, 0]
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
                branch = prepared or (
                    depth.branch(collector.replay, starts)
                    if depth is not None
                    else None
                )
                if tri is not None and not staged_camera:
                    pair = tri.prepare(collector.replay, starts, branch)
                if args.anticipate:
                    from research_a.online.anticipation import physical_targets
                    starts.update(physical_targets(collector.replay, starts, geo))
                    row["future_valid"] = starts["future_valid"].float().mean(0).tolist()
                row.update(policy.update(starts, horizon, branch, tri=tri, pair=pair,
                                         tri_weight=args.tri_weight), horizon=horizon)
                actor_updates += 1
                row["actor_updates"] = actor_updates
            if args.profile_phases:
                torch.cuda.current_stream().synchronize()
                updated = perf_counter()
            if pending:
                stats, row["simulation_s"] = pending.finish()
                row["transitions"] = collector.replay.count * args.envs
            row["transitions"] += prior_transitions
            if args.tgi_cold:
                replay = collector.replay
                if row["transitions"] - step_count * args.envs < 200_000_000:
                    update_scales(model, geo, replay, step_count)
                slots = torch.arange(replay.count-step_count, replay.count, device=env.device) % replay.capacity
                loads = replay.data["foot_force"][slots, :, :, 2]
                row.update(pushes=int(replay.data["impulse_velocity"][slots].ne(0).any(-1).sum()),
                           single_support=float(((loads >= 35) & (loads.flip(-1) <= 10)).any(-1).float().mean()),
                           wm_norm_count=int(model.input_stats.count))
            if env.continuous:
                c = env.curriculum
                row.update(course_levels=c.current.tolist(), course_windows=c.windows.tolist(),
                           gait_unlocked=c.unlocked, gait_window=c.flat_last, gait_streak=c.streak)
            if env.recovery_starts is not None:
                row["recovery_resets"] = env.recovery_starts.used
            if obstacle_replay is not None:
                row.update(obstacle_replay.metrics())
            if args.m6:
                row["midstride_resets"] = int(collector.midstride.used)
                row["omni_worlds"] = int(env.omni.sum())
            row["falls_or_exits"] = int(stats[0])
            if collector.landing_exploration is not None:
                row["landing_exploration"] = collector.landing_exploration.report()
            if args.profile_phases:
                torch.cuda.current_stream().synchronize()
                row["publish_s"] = perf_counter() - updated
                free, total = torch.cuda.mem_get_info()
                device_peak = max(device_peak, total - free)
                row.update(
                    actor_critic_s=updated - predicted,
                    cuda_device_used_bytes=total - free,
                    cuda_device_peak_sampled_bytes=device_peak,
                )
            row["time_s"] = perf_counter() - started
            row["timed_transitions"] = row["transitions"] - initial_transitions
            row["steps_per_second"] = row["timed_transitions"] / row["time_s"]
            row["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
            if depth is not None:
                row.update(depth.metrics())
            print(json.dumps(row, allow_nan=False), file=log)
            if iteration == 1 or iteration % 25 == 0 or iteration == args.rounds:
                print(json.dumps(row, allow_nan=False), flush=True)
            best = False
            if args.eval_rows and (iteration % args.eval_every == 0 or iteration == args.rounds):
                eval_started = perf_counter()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    evaluation_config = dict(config, scan_source="pstm") if env.continuous else config
                    outcomes = evaluate(
                        policy.ema, evaluation_config, args.eval_rows, args.episode_steps, args.eval_seed,
                        repeats=args.eval_repeats, actor_observation=args.actor_observation,
                        pstm_backend=args.pstm_backend, query_layout=args.query_layout,
                        fpm_weights=fpm_weights, fpm_online=args.fpm_online, fpm_active=fpm_active,
                        btp=btp,
                    )
                if env.continuous:
                    from research_a.online import course_diagnostics
                    progress = course_diagnostics.assess(outcomes, iteration, progress, env.curriculum)
                    diagnostic = course_diagnostics.replay_check(collector, model, geo, args.seed+iteration)
                    (args.output / f"diagnostic_{iteration}.json").write_text(
                        json.dumps(diagnostic, indent=2, allow_nan=False)+"\n")
                else:
                    progress = assess(outcomes, iteration, progress)
                best = progress["new_best"]
                (args.output / f"eval_{iteration}.json").write_text(
                    json.dumps(dict(progress=progress, outcomes=outcomes), allow_nan=False, indent=2)+"\n"
                )
                torch.cuda.synchronize()
                evaluation_s = perf_counter()-eval_started
                started += evaluation_s
                print(json.dumps(dict(progress=progress, evaluation_s=evaluation_s)), flush=True)
            if args.unified_c and iteration % args.eval_every == 0:
                eval_started = perf_counter()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    progress = validate(policy, fpm_weights, config, run, env.curriculum, iteration, args.output, progress)
                torch.cuda.synchronize()
                started += perf_counter() - eval_started
                best = progress["new_best"]
                print(json.dumps(progress, allow_nan=False), flush=True)
            if env.continuous and save_requested:
                progress = dict(progress, stop="requested_save")
                print(json.dumps(dict(stop="requested_save", round=iteration)), flush=True)
            stop = args.transfer_stage and progress.get("stop")
            save_step = iteration - first_round + 1 if args.m6 else iteration
            if (save_step % args.save_every == 0 or iteration == args.rounds or stop
                    or (not args.m6 and (best or (args.tgi_cold and full_milestone(iteration))))):
                saving = perf_counter()
                if env.continuous:
                    (args.output / f"curriculum_{iteration}.json").write_text(
                        json.dumps(env.curriculum.report(), indent=2)+"\n")
                save_round(
                    args.output,
                    dict(
                        round=iteration, progress=progress,
                        continuous_state=env.curriculum.state_dict() if env.continuous else None,
                        restart=course_restart.snapshot(collector, fpm_trainer, generators,
                                                        wm_updates, actor_updates) if env.continuous and not args.btp else None,
                        course_sampler=dict(tiles=[name for name, _ in atlas.specs], count=env.curriculum.count,
                                            outcomes=env.curriculum.outcomes,
                                            **(dict(current=env.curriculum.current) if args.transfer_stage else {})) if tgi else None,
                        **({"btp": btp.state_dict()} if btp is not None else {}),
                        fpm=fpm_weights,
                        fpm_active=fpm_active,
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
                        ppo_optimizer=ppo.optimizer.state_dict() if ppo else None,
                    ), best=best, tiered=args.tgi_cold, final=iteration == args.rounds or bool(stop),
                )
                started += perf_counter()-saving
            if stop:
                break
    if args.eval_rows and not args.from_scratch:
        (args.output / "after.json").write_text(
            json.dumps(
                evaluate(
                    policy.ema,
                    config,
                    args.eval_rows,
                    args.episode_steps,
                    args.eval_seed,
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
