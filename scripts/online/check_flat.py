"""Validate the 29-channel action contract and headless flat G1 physics."""

import argparse
import json
import time

import mujoco
import numpy as np
import torch
import warp as wp

from research_a.online.env import FlatG1
from research_a.paths import RESULTS
from research_a.robots.g1 import CONTROL_DECIMATION, CONTROL_DT, SIM_DT

# Regression guards for these fixed, short traces, not training success criteria.
LIMITS = {
    "pelvis_m": 1e-4,
    "orientation_rad": 1e-3,
    "joint_rad": 1e-3,
    "linear_m_s": 1e-2,
    "angular_rad_s": 1e-2,
    "joint_rad_s": 1e-2,
}


def check_channels(env):
    model = env.model
    default = model.key("init_state").qpos[7:]
    # Independent CPU routing by named joint, without using the GPU permutation.
    ctrl_index = [
        int(np.flatnonzero(model.actuator_trnid[:, 0] == model.joint(name).id).item())
        for name in env.joints.names
    ]
    commands = torch.zeros_like(env.ctrl)
    cpu, gpu, rows = [], [], []
    for sign in (1, -1):
        for start in range(0, 29, env.num_envs):
            env.reset()
            commands.zero_()
            channels = list(range(start, min(29, start + env.num_envs)))
            for row, j in enumerate(channels):
                commands[row, j] = sign * 0.4
            state, target, _, _ = env.step(commands)
            for row, j in enumerate(channels):
                expected = default.copy()
                expected[j] += sign * 0.1
                np.testing.assert_allclose(
                    target[row].cpu(), expected, atol=1e-7, rtol=0
                )
                np.testing.assert_allclose(
                    env.ctrl[row, ctrl_index].cpu(), expected, atol=1e-7, rtol=0
                )
                d = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, d, model.key("init_state").id)
                d.ctrl[ctrl_index] = expected
                mujoco.mj_step(model, d, nstep=CONTROL_DECIMATION)
                actual = state[row].cpu().numpy()
                if (
                    sign * (actual[7 + j] - default[j]) <= 0
                    or sign * (d.qpos[7 + j] - default[j]) <= 0
                ):
                    raise AssertionError(f"Wrong response for {env.joints.names[j]}")
                cpu.append(np.r_[d.qpos, d.qvel])
                gpu.append(actual)
                rows.append(
                    {
                        "joint": env.joints.names[j],
                        "ctrl": ctrl_index[j],
                        "offset_rad": sign * 0.1,
                        "cpu_delta_rad": float(d.qpos[j + 7] - default[j]),
                        "gpu_delta_rad": float(actual[j + 7] - default[j]),
                    }
                )
    diff = np.abs(np.array(cpu) - np.array(gpu))
    if (
        not np.isfinite(diff).all()
        or diff[:, :36].max() > 1e-5
        or diff[:, 36:].max() > 1e-3
    ):
        raise AssertionError("Single-channel CPU/GPU response mismatch")
    return {
        "max_qpos": float(diff[:, :36].max()),
        "max_qvel": float(diff[:, 36:].max()),
        "trials": rows,
    }


def check_landing(env, height, steps=25):
    env.reset()
    m = env.model
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("init_state").id)
    env.qpos[:, 2] += height
    d.qpos[2] += height
    actions = torch.zeros_like(env.ctrl)
    errors = []
    hits = []
    ground = m.geom("ground").id
    foot_ids = [
        i
        for i in range(m.ngeom)
        if "_foot" in m.geom(i).name and m.geom(i).name.endswith("_collision")
    ]
    data = env.sim.wp_data
    for _ in range(steps):
        mujoco.mj_step(m, d, nstep=CONTROL_DECIMATION)
        state, _, _, _ = env.step(actions)
        q = state[0].cpu().numpy()
        pos = np.linalg.norm(q[:3] - d.qpos[:3])
        angle = 2 * np.arccos(
            np.clip(
                abs(np.dot(q[3:7].astype(float), d.qpos[3:7]))
                / np.linalg.norm(q[3:7].astype(float)),
                0,
                1,
            )
        )
        errors.append(
            [
                pos,
                angle,
                np.max(abs(q[7:36] - d.qpos[7:])),
                np.max(abs(q[36:39] - d.qvel[:3])),
                np.max(abs(q[39:42] - d.qvel[3:6])),
                np.max(abs(q[42:] - d.qvel[6:])),
            ]
        )
        # Both steppers expose contacts of the last substep, before integration.
        n = int(data.nacon.numpy()[0])
        pairs = data.contact.geom.numpy()[:n][data.contact.worldid.numpy()[:n] == 0]

        def on_floor(contacts):
            return bool(
                ((contacts == ground).any(1) & np.isin(contacts, foot_ids).any(1)).any()
            )

        hits.append([on_floor(d.contact.geom), on_floor(pairs)])
    if not all(np.any(hits, axis=0)) or np.any(np.diff(hits, axis=1)):
        raise AssertionError(f"Ground contact mismatch: {hits}")
    peak = dict(zip(LIMITS, np.max(errors, axis=0).tolist(), strict=True))
    if not all(peak[k] <= tol for k, tol in LIMITS.items()):
        raise AssertionError(f"Landing mismatch: {peak}")
    return {
        "height_offset_m": height,
        "steps": steps,
        "first_contact_control_step": (np.argmax(hits, axis=0) + 1).tolist(),
        "peak": peak,
    }


def check_reset(env):
    env.reset()
    actions = torch.zeros_like(env.ctrl)
    for _ in range(4):
        env.step(actions)
    state = env.state()
    old_episode = env.episode.clone()
    env.reset(torch.tensor([0], device=env.device))
    torch.testing.assert_close(env.state()[1:], state[1:], rtol=0, atol=0)
    torch.testing.assert_close(env.state()[0, :36], env.initial)
    torch.testing.assert_close(
        env.episode - old_episode,
        (torch.arange(env.num_envs, device=env.device) == 0).long(),
    )
    torch.testing.assert_close(env.time, env.steps * CONTROL_DT)
    after, *_ = env.step(actions)
    torch.testing.assert_close(env.time, env.steps * CONTROL_DT)
    if env.num_envs > 1 and not (after[0, 2] > after[1, 2]):
        raise AssertionError("Reset leaked into another environment")


def benchmark(env, steps):
    env.reset()
    rng = torch.Generator(device=env.device).manual_seed(108)
    commands = (
        torch.rand((steps, env.num_envs, 29), generator=rng, device=env.device) * 0.2
        - 0.1
    )
    fallen_count = timeout_count = 0
    finite = torch.ones((), device=env.device, dtype=torch.bool)
    nacon = wp.to_torch(env.sim.wp_data.nacon)
    nefc = wp.to_torch(env.sim.wp_data.nefc)
    peaks = torch.zeros(2, device=env.device, dtype=torch.int32)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for action in commands:
        s, _, fall, timeout = env.step(action)
        finite &= torch.isfinite(s).all()
        peaks = torch.maximum(peaks, torch.stack([nacon[0], nefc.max()]))
        ids = torch.where(fall | timeout)[0]
        fallen_count += int(fall.sum())
        timeout_count += int(timeout.sum())
        env.reset(ids)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if (
        not finite
        or peaks[0] >= env.sim.wp_data.naconmax
        or peaks[1] >= env.sim.wp_data.njmax
    ):
        raise AssertionError("Non-finite state or capacity reached")
    return {
        "worlds": env.num_envs,
        "control_steps": steps,
        "transitions": steps * env.num_envs,
        "seconds": elapsed,
        "transitions_s": steps * env.num_envs / elapsed,
        "falls": fallen_count,
        "timeouts": timeout_count,
        "max_batch_contacts": int(peaks[0]),
        "max_constraints_per_world": int(peaks[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.cuda.init()
    free_before = torch.cuda.mem_get_info()[0]
    env = FlatG1(args.envs)
    check_reset(env)
    channels = check_channels(env)
    landings = [check_landing(env, h) for h in (0.0, 0.05)]
    perf = benchmark(env, args.steps)
    report = {
        "device": torch.cuda.get_device_name(0),
        "device_used_delta_mib": (free_before - torch.cuda.mem_get_info()[0]) / 2**20,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "sim_dt_s": SIM_DT,
        "decimation": CONTROL_DECIMATION,
        "solver_iterations": env.model.opt.iterations,
        "ls_iterations": env.model.opt.ls_iterations,
        "reset_check": True,
        "landing_limits": LIMITS,
        "mujoco": mujoco.__version__,
        "cuda_graph": env.sim.use_cuda_graph,
        "channels": channels,
        "landings": landings,
        "benchmark": perf,
    }
    out = RESULTS / "m0_2" / f"flat_{args.envs}.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out, channels["max_qpos"], channels["max_qvel"], landings, perf)


if __name__ == "__main__":
    main()
