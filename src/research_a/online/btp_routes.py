"""Bounded lateral freedom on a moving G1 command, shared by physics and imagination."""

import math

import numpy as np
import torch

from research_a.robots.g1 import CONTROL_DT

# Replay stores a path in world coordinates and the episode clock at this tick.
# x0, y0, signed amplitude, wave number, mean speed, speed amplitude, frequency,
# speed phase, corridor half width, episode time (seconds).
WIDTH = 10
M5_WIDTH = 13  # insert mode, onset, signed intensity before the clock
MODES = ("curve", "reverse", "strafe", "pivot")


def maneuver(route, offset=0):
    mode, onset, strength, clock = route[:, 9:].unbind(1)
    elapsed = clock + offset * CONTROL_DT - onset
    # 0.5 s cosine ramps, 1.5 s constant body command.
    ramp = (torch.minimum(elapsed, 2.5 - elapsed) * 2).clamp(0, 1)
    mix = (0.5 - 0.5 * (math.pi * ramp).cos()) * (mode != 0)
    target = torch.stack(
        (
            -0.34 * strength.abs() * (mode == 1),
            0.32 * strength * (mode == 2),
            0.72 * strength * (mode == 3),
        ),
        1,
    )
    # Mode 4 stores two body-frame headings and a periodic switch schedule.
    # A replay start needs only its episode clock, never future observations.
    omni = mode == 4
    speed, delay, period, yaw_rate = route[:,4:8].unbind(1)
    t = clock + offset * CONTROL_DT - delay
    phase = t.clamp_min(0) / period.clamp_min(1.)
    alternation = 1 - ((phase % 2) - 1).abs()
    blend = ((alternation - .5) * period / .35 + .5).clamp(0,1)
    vx = torch.lerp(onset.cos(), strength.cos(), blend)
    vy = torch.lerp(onset.sin(), strength.sin(), blend)
    goal = torch.stack((speed*vx,speed*vy,yaw_rate*(1-2*blend)),1)
    goal = goal * (t/.30).clamp(0,1)[:,None]
    return torch.where(omni,1.,mix),torch.where(omni[:,None],goal,target)


def sample(start, stage, enabled, generator):
    """Increase curvature and yaw perturbation with the learned course level."""
    u = torch.rand((len(start), 8), device=start.device, generator=generator)
    difficulty = (stage.float() / 16).clamp(0, 1)
    sign = torch.where(u[:, 0] < 0.5, -1.0, 1.0)
    amp = sign * (0.05 + 0.10 * difficulty) * (0.5 + 0.5 * u[:, 1])
    # Offset cosine starts tangent to the x axis; turns reverse every half period.
    k = 2 * math.pi / (3.8 - 0.9 * difficulty + 0.6 * u[:, 2])
    speed = 0.48 + (0.04 + 0.10 * difficulty) * u[:, 3]
    delta = (0.06 + 0.10 * difficulty) * (0.5 + 0.5 * u[:, 4])
    omega = 2 * math.pi / (5 + 3 * u[:, 5])
    phase = u[:, 6] * 2 * math.pi
    width = 0.12 + 0.18 * difficulty
    yaw = (2 * u[:, 7] - 1) * (0.12 + 0.40 * difficulty) * enabled
    params = torch.stack(
        (
            start[:, 0],
            start[:, 1],
            amp * enabled,
            k,
            torch.where(enabled, speed, 0.45),
            delta * enabled,
            omega,
            phase,
            width * enabled,
            torch.zeros_like(speed),
        ),
        1,
    )
    return params, yaw


def path(pos, route, offset=0):
    x0, y0, a, k, base, delta, omega, phase, width = route[:, :9].unbind(1)
    clock = route[:, -1]
    angle = k * (pos[:, 0] - x0)
    slope = a * k * angle.sin()
    lateral = pos[:, 1] - y0 - a * (1 - angle.cos())
    outside = lateral - lateral.clamp(-width, width)
    speed = base + delta * (phase + omega * (clock + offset * CONTROL_DT)).sin()
    return slope, outside, speed, a * k * k * angle.cos()


def command(state, route, offset=0):
    """Recompute the body command with the simulated pose. No future samples."""
    p, r = state[:2]
    slope, outside, speed, curvature = path(p, route, offset)
    yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    c, s = yaw.cos(), yaw.sin()
    vy = speed * slope - (0.85 * outside).clamp(-0.22, 0.22)
    error = slope.atan() - yaw
    turn = speed * curvature / (1 + slope.square()) + 1.3 * torch.atan2(
        error.sin(), error.cos()
    )
    result = torch.stack(
        (
            (c * speed + s * vy).clamp(-0.2, 0.85),
            (-s * speed + c * vy).clamp(-0.35, 0.35),
            turn.clamp(-0.75, 0.75),
        ),
        1,
    )

    if route.shape[1] == M5_WIDTH:
        mix, target = maneuver(route, offset)
        result = torch.lerp(result, target, mix[:, None])
    return result


def route_adjustment(state, following, cmd, route, offset):
    """Reward forward progress; lateral deviation inside the corridor is free."""
    slope, _, _, _ = path(state[0], route, offset)
    outside = path(following[0], route, offset + 1)[1]
    step = following[0] - state[0]
    along = (step[:, 0] + slope * step[:, 1]) / (1 + slope.square()).sqrt()
    # Replace the old isotropic tracking term: allow small lateral velocities
    # without weakening tracking along the requested direction.
    v = (following[1].mT @ following[3].unsqueeze(2)).squeeze(2)[:, :2]
    u = cmd[:, :2]
    diff = v - u
    unit = u / u.norm(dim=1, keepdim=True).clamp_min(0.05)
    axial = (diff * unit).sum(1)
    lateral = diff[:, 1] * unit[:, 0] - diff[:, 0] * unit[:, 1]
    relaxed = axial.square() + (lateral.abs() - 0.12).relu().square()
    delta = (
        2
        * CONTROL_DT
        * ((-relaxed / 0.25).exp() - (-diff.square().sum(1) / 0.25).exp())
    )
    # Keep the standard stationary examples and the straight gait gate unchanged.
    moving = (cmd[:, :2].square().sum(1) > 0.0025) & (route[:, 8] > 0)
    bonus = (
        delta
        + 0.5 * along.clamp(-0.02, 0.02)
        - CONTROL_DT * 2 * outside.square().clamp_max(1.0)
    )
    if route.shape[1] == M5_WIDTH:
        # During ramps too, use only the original full vector tracking reward.
        moving = moving & (maneuver(route, offset)[0] == 0)
    return torch.where(moving, bonus, 0.0)


class MechanicalWork:
    """Differentiable approximation of absolute joint work per control interval."""

    def __init__(self, model, joints):
        if not (
            np.all(model.actuator_gaintype == 0)
            and np.all(model.actuator_biastype == 1)
            and np.all(model.actuator_dyntype == 0)
            and np.all(model.actuator_forcelimited)
            and not np.any(model.jnt_actfrclimited)
        ):
            raise ValueError(
                "Expected G1 direct position servos with actuator force limits"
            )

        def ordered(values):
            return joints.from_controls(joints.default.new_tensor(values.copy()))

        self.gain = ordered(model.actuator_gainprm[:, 0])
        self.bias, self.kq, self.kv = map(ordered, model.actuator_biasprm[:, :3].T)
        self.lo, self.hi = map(ordered, model.actuator_forcerange.T)
        self.weight = float(model.body_mass.sum() * np.linalg.norm(model.opt.gravity))

    def torque(self, q, dq, target):
        return (self.gain * target + self.bias + self.kq * q + self.kv * dq).clamp(
            self.lo, self.hi
        )

    def __call__(self, state, following, target):
        q = (state[2] + following[2]) * 0.5
        v = (state[5] + following[5]) * 0.5
        return CONTROL_DT * (self.torque(q, v, target) * v).abs().sum(1)


def reset(env, rows, stage, enabled):
    params, yaw = sample(env.qpos[rows, :2], stage, enabled, env.rng)
    if env.route.shape[1] == M5_WIDTH:
        u = torch.rand((len(params), 3), device=params.device, generator=env.rng)
        mode = (4 * u[:, 0]).floor()
        if not env.training:
            # Each block of six tiles gets the same task across all families.
            ids = torch.arange(env.num_envs, device=params.device)[rows]
            mode = (ids // 6 % 4).float()
        onset = 2.4 + 4.0 * u[:, 1]
        strength = torch.where(u[:, 2] < 0.5, -1.0, 1.0) * (
            0.7 + 0.3 * (2 * u[:, 2] - 1).abs()
        )
        params = torch.cat(
            (
                params[:, :9],
                torch.stack((mode * enabled, onset, strength), 1),
                params[:, -1:],
            ),
            1,
        )
    if getattr(env, "m6", False):
        omni = env.omni[rows]
        u = torch.rand((len(params),8),device=params.device,generator=env.rng)
        # Equal probability of sustained reverse, left, right, and two
        # arbitrary-heading switch families. The latter can also turn.
        kind = (u[:,0]*5).long()
        first = torch.where(kind==0,math.pi,torch.where(kind==1,math.pi/2,
                            torch.where(kind==2,-math.pi/2,(u[:,1]*2-1)*math.pi)))
        second = torch.where(kind<3,first,first + .6 + u[:,2]*(2*math.pi-1.2))
        custom = torch.stack((.24+.16*u[:,3],.4*u[:,4],3.+3.*u[:,5],
                    (kind==4)*(.8*u[:,6]-.4),-torch.ones_like(first),
                    torch.full_like(first,4.),first,second),1)
        params[:,4:12] = torch.where(omni[:,None],custom,params[:,4:12])
        yaw = torch.where(omni,(u[:,7]*2-1)*math.pi,yaw)
    env.route[rows] = params
    env.qpos[rows, 3] = (yaw / 2).cos()
    env.qpos[rows, 6] = (yaw / 2).sin()


def snapshot(env):
    route = env.route.clone()
    route[:, -1] = env.steps * CONTROL_DT
    return route


class WorkMeter:
    """Integrate actuator work using the ten simulator substeps per control tick."""

    def __init__(self, env):
        import warp as wp

        self.e = env
        self.tau = wp.to_torch(env.sim.wp_data.qfrc_actuator)[:, 6:]
        self.last = env.qvel[:, 6:].clone()
        self.joules = env.qpos.new_zeros(env.num_envs)

    def __call__(self, tick):
        from research_a.robots.g1 import SIM_DT

        if tick == 0:
            self.joules.zero_()
        self.joules.add_(SIM_DT * (self.tau * self.last).abs().sum(1))
        self.last.copy_(self.e.qvel[:, 6:])
