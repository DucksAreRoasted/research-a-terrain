"""Episode-scoped correlated PPO exploration and measured forward landing events."""

import math

import torch

from research_a.online.recovery_starts import (
    describe_transfer,
    foot_trace,
    is_forward_step,
)

STARTUP = 32
RAMP = 10
FOLLOW = 250


def next_correlated_noise(innovation, previous, rho, fresh):
    continuing = rho * previous + math.sqrt(1 - rho**2) * innovation
    return torch.where(fresh[:, None], innovation, continuing)


class LandingExploration:
    def __init__(self, env, seed, std, probability=0.1, *, backend="scene"):
        self.env = env
        self.trace_model = getattr(env, "model", None)
        self.geometry = None
        self.trace_options = {}
        if backend == "robot":
            import mujoco

            from research_a.online.env import flat_model

            # Only foot kinematics are needed here. Keep the actual contacts,
            # actions and poses from the full terrain simulation.
            robot = flat_model(foot_sensors=True)
            if robot.nq != env.model.nq or any(
                robot.joint(i).name != env.model.joint(i).name
                for i in range(robot.njnt)
            ):
                raise ValueError("Landing model and simulation joint order differ")
            self.trace_model = robot
            self.trace_options = {"data": mujoco.MjData(robot)}
        elif backend == "batched":
            from research_a.online.landing_geometry import LandingGeometry

            self.geometry = LandingGeometry(env.model, env.device)
        elif backend != "scene":
            raise ValueError("Unknown landing backend")
        self.std = std
        self.probability = probability
        self.generator = torch.Generator(device=env.device).manual_seed(seed)
        self.selected = torch.zeros_like(env.steps, dtype=torch.bool)
        self.previous = torch.zeros_like(env.ctrl)
        self.first = env.steps.new_full(env.steps.shape, -1)
        self.first_foot = self.first.clone()
        self.second = self.first.clone()
        self.second_x = env.steps.new_zeros(env.steps.shape, dtype=torch.float32)
        self.third = torch.zeros_like(self.selected)
        self.armed = torch.zeros_like(self.selected[:, None].expand(-1, 2)).clone()
        self.last_force = torch.zeros_like(self.armed, dtype=torch.float32)
        self.poses = env.qpos.new_zeros(FOLLOW + 1, env.num_envs, 36)
        self.loads = env.qpos.new_zeros(FOLLOW, env.num_envs, 2)
        self.counts = env.steps.new_zeros(8)
        if getattr(env, "unified_c", False):
            self.ordinary = env.steps.new_zeros(8)

    def offset(self, template):
        e = self.env
        fresh = e.steps == 0
        ids = fresh.nonzero().flatten()
        if len(ids):
            chosen = torch.rand(len(ids), device=e.device, generator=self.generator)
            self.selected[ids] = (chosen < self.probability) & (e.draw[1][ids] == 0)
            self.counts[0] += (e.draw[1][ids] == 0).sum()
            self.counts[1] += self.selected[ids].sum()
            self.first[ids] = -1
            self.first_foot[ids] = -1
            self.second[ids] = -1
            self.third[ids] = False
            self.armed[ids] = False
            self.last_force[ids] = 0
            self.poses[0, ids] = e.qpos[ids]
        remaining = torch.where(self.first < 0, RAMP, self.first + RAMP - e.steps)
        weight = torch.minimum(remaining, STARTUP - e.steps).clamp(0, RAMP) / RAMP
        weight *= self.selected
        innovation = torch.randn(
            template.shape, device=e.device, generator=self.generator
        )
        self.previous = next_correlated_noise(innovation, self.previous, 0.90, fresh)
        # Store the realized exogenous offset. Conditioned on it, PPO still
        # samples from the Actor's original independent Gaussian.
        return weight[:, None] * self.std * self.previous

    def observe(self, successor, terminal):
        e = self.env
        eligible = (e.draw[1] == 0) if hasattr(self, "ordinary") else self.selected
        idx = (eligible & (e.steps <= FOLLOW)).nonzero().flatten()
        if not len(idx):
            return
        tick = e.steps[idx]
        force = e.foot_forces[idx, :, :, 2].mean(1)
        self.poses[tick, idx] = successor[idx, :36]
        self.loads[tick - 1, idx] = force
        prev = self.last_force[idx]
        off = (force <= 10) & (force.flip(-1) >= 35)
        prev_off = (prev <= 10) & (prev.flip(-1) >= 35)
        self.armed[idx] |= off & prev_off
        hits = self.armed[idx] & (force >= 35) & (prev >= 35)
        self.armed[idx] &= ~hits
        self.last_force[idx] = force
        separate = hits & ~hits.all(dim=1, keepdim=True) & ~terminal[idx, None]
        if self.geometry is None:
            self._scalar_hits(idx, tick, separate, successor)
        else:
            self._batched_hits(idx, tick, separate, successor)
        second = self.second[idx]
        confirmed = (
            (second >= 0)
            & (tick == second + 25)
            & ~terminal[idx]
            & self.third[idx]
            & (successor[idx, 0] > self.second_x[idx])
        )
        chosen = self.selected[idx]
        finished = terminal[idx] | (tick == FOLLOW)
        self.counts[5] += (confirmed & chosen).sum()
        self.counts[6] += (finished & chosen).sum()
        if hasattr(self, "ordinary"):
            self.ordinary[5] += (confirmed & ~chosen).sum()
            self.ordinary[6] += (finished & ~chosen).sum()
        ramp_end = (self.first[idx] + RAMP).clamp_max(STARTUP)
        self.counts[7] += (confirmed & chosen & (second - 1 >= ramp_end)).sum()

    def _scalar_hits(self, idx, tick, separate, successor):
        e = self.env
        for row, foot in separate.nonzero().tolist():
            world = int(idx[row])
            step = int(tick[row])
            if self.second[world] >= 0:
                self.third[world] |= foot == self.first_foot[world]
                continue
            if self.first[world] >= 0 and foot == self.first_foot[world]:
                continue
            path = foot_trace(
                self.trace_model,
                self.poses[: step + 1, world].cpu().numpy(),
                foot,
                e.origins[world].cpu().numpy(),
                **self.trace_options,
            )
            event = describe_transfer(
                self.loads[:step, world].cpu().numpy(), path, foot
            )
            if not is_forward_step(event):
                continue
            counts = self.counts if self.selected[world] else self.ordinary
            if self.first[world] < 0:
                self.first[world] = step
                self.first_foot[world] = foot
                counts[2] += 1
            else:
                self.second[world] = step
                self.second_x[world] = successor[world, 0]
                counts[3] += 1
                counts[4] += step - 1 >= min(STARTUP, int(self.first[world]) + RAMP)

    def _batched_hits(self, idx, tick, separate, successor):
        row, foot = separate.nonzero(as_tuple=True)
        if not len(row):
            return
        # At most one hit per world, since simultaneous contacts are excluded.
        world = idx[row]
        step = tick[row]
        same = foot == self.first_foot[world]
        done = self.second[world] >= 0
        self.third[world] |= done & same
        valid = (
            self.geometry.forward_steps(
                self.poses, self.loads, world, foot, step, self.env.origins
            )
            & ~done
            & ~same
        )
        prior = self.first[world]
        first = valid & (prior < 0)
        second = valid & (prior >= 0)
        self.first[world] = torch.where(first, step, prior)
        self.first_foot[world] = torch.where(first, foot, self.first_foot[world])
        self.second[world] = torch.where(second, step, self.second[world])
        self.second_x[world] = torch.where(
            second, successor[world, 0], self.second_x[world]
        )
        normal = step - 1 >= (prior + RAMP).clamp_max(STARTUP)
        events = torch.stack((first, second, second & normal))
        chosen = self.selected[world]
        self.counts[2:5] += (events & chosen).sum(1)
        if hasattr(self, "ordinary"):
            self.ordinary[2:5] += (events & ~chosen).sum(1)

    def report(self):
        names = (
            "flat_started",
            "perturbed_started",
            "first_steps",
            "opposite_steps",
            "opposite_steps_at_normal_noise",
            "stable_second_steps",
            "perturbed_finished",
            "stable_second_steps_at_normal_noise",
        )
        report = dict(zip(names, self.counts.tolist(), strict=True))
        if hasattr(self, "ordinary"):
            report["ordinary_started"] = (
                report["flat_started"] - report["perturbed_started"]
            )
            report.update(
                {"ordinary_" + names[i]: int(self.ordinary[i]) for i in (2, 3, 5)}
            )
            report["ordinary_finished"] = int(self.ordinary[6])
        return report

    def state_dict(self):
        state = {k: v.cpu() for k, v in vars(self).items() if torch.is_tensor(v)}
        return {**state, "rng": self.generator.get_state()}

    def load_state_dict(self, state):
        self.generator.set_state(state["rng"])
        for k, v in state.items():
            if k != "rng":
                getattr(self, k).copy_(v)
