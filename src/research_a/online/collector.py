"""Flat cold-start behavior. Physics and the replay writer share the caller stream."""

import torch
from torch import nn

from research_a.models.rollout import unpack
from research_a.online.normalization import HistoryNorm
from research_a.online.replay import FRAME, HISTORY, OnlineReplay
from research_a.online.tgi_flat import update_commands
from research_a.robots.g1 import SIM_DT

PROFILES = {"laptop_5070": (256, 128), "server_l40": (4096, 2048)}


def proprioception(state, default, previous):
    """Ideal proprioception for M0. No global position, heading or episode ID."""
    w, xyz = state[:, 3:4], state[:, 4:7]

    def local(v):
        cross = torch.linalg.cross(xyz, v)
        return v + 2 * (torch.linalg.cross(xyz, cross) - w * cross)

    gravity = torch.zeros_like(xyz)
    gravity[:, 2] = -1
    return torch.cat(
        (
            local(gravity),
            local(state[:, 36:39]),
            state[:, 39:42],
            state[:, 7:36] - default,
            state[:, 42:],
            previous,
        ),
        -1,
    )


class ColdActor(nn.Module):
    def __init__(self, *, linear_actions=False, config=None):
        super().__init__()
        config = config or {}
        self.linear_actions = config.get("linear_actions", linear_actions)
        self.tgi_optim = config.get("tgi_optim", False)
        self.action_noise = config.get("action_noise", 0.08)
        self.imag_noise = config.get("imag_noise", 0.08)
        self.norm = HistoryNorm() if config.get("normalize") else None
        self.net = nn.Sequential(
            nn.Linear(HISTORY * (FRAME + 1) + 3, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 29),
        )

        if self.norm is not None:
            with torch.no_grad():
                self.net[-1].weight.mul_(0.01)
                self.net[-1].bias.zero_()

    def mean(self, history, mask, command):
        if self.norm is not None:
            return self.net(self.norm(history, mask, command))
        x = torch.cat((history.flatten(1), mask.to(history.dtype), command), 1)
        return self.net(x)

    def transform(self, action):
        return action if self.linear_actions else action.tanh()

    def forward(self, history, mask, command, epsilon):
        return self.transform(
            self.mean(history, mask, command) + self.action_noise * epsilon
        )


class Collector:
    def __init__(self, env, actor, *, seed=108, capacity=200, course=None, depth=None):
        if env.loads is None or env.steps.any():
            raise ValueError("Start at reset with foot_sensors=True")
        self.env = env
        self.actor = actor
        env.joints.linear_actions = actor.linear_actions
        n = env.num_envs
        self.replay = OnlineReplay(n, env.device, capacity)
        self.generator = torch.Generator(device=env.device).manual_seed(seed)
        self.history = env.qpos.new_zeros(n, HISTORY, FRAME)
        self.motion = env.qpos.new_zeros(n, 5, 10) if getattr(actor, "m8", False) else None
        self.command = env.qpos.new_zeros(n, 3)
        self.flat_reward = None
        self.course = course
        if depth is not None and course is None:
            raise ValueError("Depth collection requires course geometry")
        self.depth = depth
        self.mirror = None
        self.policy_inputs = None
        self.landing_exploration = None
        self.midstride = None
        if getattr(env, "m6", False):
            from research_a.online.m6_starts import MidStride
            self.midstride = MidStride(env)
        self.fpm_online = getattr(depth, "fpm_online", False)
        if self.fpm_online and env.foot_forces is None:
            raise ValueError("Online FPM requires full foot contact forces")
        self.heading_target = env.qpos.new_zeros(n)
        self.lag = torch.arange(HISTORY - 1, -1, -1, device=env.device)
        self.active = torch.zeros(n, 2, device=env.device, dtype=torch.bool)

    @torch.no_grad()
    def collect(self, steps=5, policy_version=0, *, update_norm=True, filter_noise=None):
        """Optionally filter the unit Gaussian action innovations before policy scaling."""
        if steps < 1:
            raise ValueError("Expected a positive number of transitions")
        e = self.env
        stats = e.steps.new_zeros(4)
        for _ in range(steps):
            cold = getattr(e, "cold", None)
            if cold is not None:
                impulse = cold.push(e.steps, e.qvel, e.rng)
            state = e.state()
            if self.flat_reward is not None:
                update_commands(
                    self.command, self.heading_target, state, e.steps, self.generator
                )
            extras = {}
            if self.course is not None:
                if getattr(e, "tile", None) is not None:
                    extras["tile"] = e.tile
                course_state = unpack(state)
                if getattr(e, "unified_c", False):
                    self.command.copy_(e.training_command(self.course, course_state))
                    extras["family"] = torch.where(e.draw[1] > 0, e.draw[0] + 1, 0)
                    extras["level"] = e.draw[1]
                else:
                    self.command.copy_(self.course.command(course_state))
                    if cold is not None:
                        if getattr(e, "route", None) is not None:
                            from research_a.online import btp_routes
                            extras["route"] = btp_routes.snapshot(e)
                            self.command.copy_(btp_routes.command(course_state, extras["route"]))
                        else:
                            self.command.copy_(cold.command(self.command))
                        extras["impulse_velocity"] = impulse
                        extras["explore"] = cold.explore
            previous = e.joints.from_controls(e.ctrl)
            frame = proprioception(state, e.joints.default, previous)
            if getattr(self.depth, "noise_seed", None) is not None:
                from research_a.online.sensor_noise import imu
                frame = imu(frame, self.depth.imu_rng)
            self.history = self.history.roll(-1, 1)
            self.history[:, -1] = frame
            mask = e.steps[:, None] >= self.lag
            eps = torch.randn(e.ctrl.shape, device=e.device, generator=self.generator)
            if filter_noise is not None:
                eps = filter_noise(eps, e.steps)
            offset = (
                self.landing_exploration.offset(eps)
                if self.landing_exploration is not None
                else 0.0
            )
            if self.course is None:
                action = self.actor(self.history, mask, self.command, eps)
            else:
                if self.depth is None:
                    terrain = self.course.actor_features(course_state)
                else:
                    if getattr(self.depth, "scan_thresholds", None) is not None:
                        from research_a.online.start_sampling import describe
                        info = {}
                        terrain = self.depth.observe(state, e.steps, e.episode, self.replay.count, details=info)
                        ticks = torch.full_like(e.steps, self.replay.count)
                        scan_stats = describe(info, ticks, self.active, **self.depth.scan_thresholds)
                        extras["scan_group"] = scan_stats["group"].byte()
                        extras["scan_foot"] = scan_stats["foot"].byte()
                        extras["fpm_version"] = torch.full_like(e.steps, self.depth.fpm_version)
                    else:
                        terrain = self.depth.observe(state, e.steps, e.episode, self.replay.count,
                                                     **({"command": self.command} if cold is not None or getattr(e, "unified_c", False) else {}))
                    if getattr(self.depth, "record_versions", False):
                        extras["fpm_version"] = torch.full_like(e.steps, self.depth.fpm_version)
                    if getattr(self.depth, "feedback_scan", False):
                        # Keep WM conditioning separate from the actor depth cache.
                        extras["feedback_scan"] = terrain
                    if getattr(self.depth, "record_windows", False):
                        extras["terrain_observation"] = terrain
                if self.policy_inputs is None:
                    if self.motion is not None:
                        from research_a.online.m8 import push
                        load = e.loads.mean(1).masked_fill(e.steps[:, None] == 0, 0)
                        self.motion = push(self.motion, frame[:, 38:67], load)
                        extras["motion_frame"] = self.motion[:, -1]
                        mean = self.actor.mean(self.history, mask, self.command, terrain, self.motion)
                    else:
                        mean = self.actor.mean(self.history, mask, self.command, terrain)
                else:
                    inputs = self.actor.encode(self.history, mask, self.command, terrain)
                    mean = self.actor.predict(inputs)
                    sample = (inputs, mean, torch.zeros_like(mean) + offset)
                    if self.mirror is not None:
                        mirrored = self.actor.encode(
                            self.mirror.observations(self.history), mask,
                            self.command * self.mirror.command, self.mirror.terrain(terrain)
                        )
                        sample += (mirrored,)
                    self.policy_inputs.append(sample)
                action = self.actor.transform(mean + offset + self.actor.action_noise * eps)
            if self.actor.norm is not None and update_norm:
                if not getattr(self.actor, "freeze_proprio_norm", False):
                    self.actor.norm.observe(frame, self.command)
                if getattr(self.actor, "recipe", getattr(self.actor, "single_frame", False)):
                    local = terrain[:, :self.actor.scan_width] if getattr(self.actor, "btp_head", None) is not None else terrain
                    self.actor.extra_norm.update(local)
            if self.actor.tgi_optim:
                noise = torch.zeros_like(action)
                raw = action.clamp(-10, 10)
            else:
                noise = torch.empty_like(action).uniform_(
                    -0.02, 0.02, generator=self.generator
                )
                raw = action + noise
            requested = e.joints.default + 0.25 * raw
            successor, target, fallen, timeout = e.step(raw)
            if getattr(e, "unified_c", False):
                extras["following_command"] = e.training_command(self.course, unpack(successor))
            if self.landing_exploration is not None:
                self.landing_exploration.observe(successor, fallen | timeout)
                if getattr(e, "unified_c", False):
                    tracker = self.landing_exploration
                    extras["perturbed"] = tracker.selected
                    extras["first_landing"] = tracker.first == e.steps
                    extras["second_landing"] = tracker.second == e.steps
            if not (torch.isfinite(successor).all() & torch.isfinite(e.loads).all()):
                raise FloatingPointError("Invalid physics or foot load")
            before = self.active
            if getattr(self.actor, "recipe", getattr(self.actor, "single_frame", False)):
                self.active = e.foot_forces[:, -1].norm(dim=-1) > 1.0
            else:
                for load in e.loads.unbind(1):
                    self.active = torch.where(self.active, load > 10, load >= 35)
            if e.foot_forces is not None:
                extras["foot_force"] = e.foot_forces.mean(1)
                if self.fpm_online:
                    extras["fpm_contact"] = e.foot_forces[:, -1].norm(dim=-1) > 1.0
                if not torch.isfinite(extras["foot_force"]).all():
                    raise FloatingPointError("Invalid foot forces")
            if self.flat_reward is not None:
                extras["flat_reward"] = self.flat_reward(
                    unpack(successor),
                    self.command,
                    self.active.float(),
                    target,
                    previous,
                    extras.get("foot_force"),
                )
            self.replay.append(
                **extras,
                state=state,
                next_state=successor,
                episode=e.episode,
                step=e.steps - 1,
                fallen=fallen,
                timeout=timeout,
                frame=frame,
                command=self.command,
                previous=previous,
                action=action,
                noise=noise,
                requested=requested,
                target=target,
                policy_version=torch.full_like(e.steps, policy_version),
                load=e.loads,
                impulse=e.loads.sum(1) * SIM_DT,
                contact=before,
                next_contact=self.active,
            )
            stats += torch.stack(
                (
                    fallen.sum(),
                    timeout.sum(),
                    (requested != target).sum(),
                    self.active.sum(),
                )
            )
            if self.midstride is not None and self.replay.count % 25 == 0:
                self.midstride.capture(e,self.active,fallen|timeout)
            ids = (fallen | timeout).nonzero().flatten()
            if ids.numel():
                e.reset(ids)
                self.history[ids] = 0
                if self.motion is not None:
                    self.motion[ids] = 0
                recovery = getattr(e, "recovery_starts", None)
                self.active[ids] = recovery.contacts[ids] if recovery is not None else False
                if self.midstride is not None:
                    self.midstride.restore(e,ids)
                    self.active[ids] = self.midstride.contacts[ids]
        return stats
