"""Short-horizon IMU propagation and stance-aided translation in a known start frame."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from research_a.robots.g1 import FEET_NAMES


def estimate(model, time, joints, gyro, accel, support, initial_pose):
    """Only initial_pose is world-referenced. support contains two binary foot switches."""
    stream = pose_stream(model, initial_pose)
    next(stream)
    return np.array(
        [
            stream.send(row)
            for row in zip(time, joints, gyro, accel, support, strict=True)
        ]
    ).reshape(-1, 7)


def pose_stream(model, initial_pose):
    """Prime once, then send (time, joints, gyro, accel, support) in sensor order."""
    fk = mujoco.MjData(model)
    fk.qpos[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    geom_ids = [model.geom(name).id for name in FEET_NAMES]
    imu_offset = model.site("imu_in_pelvis").pos
    attitude = Rotation.from_quat(initial_pose[3:], scalar_first=True)
    imu_pos = initial_pose[:3] + attitude.apply(imu_offset)
    velocity = np.zeros(3)
    prev_centers = prev_axes = None
    prev_time = prev_gyro = prev_accel = prev_support = None
    output = None
    while True:
        time, joints, gyro, accel, support = yield output
        if prev_centers is not None:
            dt = time - prev_time
            # MuJoCo's Euler step integrates the updated body rate. Trapezoidal IMU
            # integration also works for offline logs at a different sample rate.
            delta = (prev_gyro + gyro) * (0.5 * dt)
            mid = attitude * Rotation.from_rotvec(0.5 * delta)
            attitude = attitude * Rotation.from_rotvec(delta)
            # The control switches at the previous sample, so use the observed
            # acceleration as a sampled signal, not the solver's exact increment.
            acc_world = mid.apply(0.5 * (prev_accel + accel)) + model.opt.gravity
            predicted_vel = velocity + dt * acc_world
        rot = attitude.as_matrix()
        fk.qpos[7:] = joints
        mujoco.mj_kinematics(model, fk)
        centers = (fk.geom_xpos[geom_ids] - imu_offset) @ rot.T
        axes = rot @ fk.geom_xmat[geom_ids].reshape(2, 3, 3)
        if prev_centers is not None:
            stable = prev_support & support
            corrected_vel = predicted_vel
            if np.any(stable):
                # Approximate the material point supporting each rolling sole by
                # its lowest box corner. Use THAT SAME point at both instants.
                corner = -np.sign(axes[:, 2, :]) * model.geom_size[geom_ids]
                foot_delta = (
                    centers
                    - prev_centers
                    + np.einsum("fij,fj->fi", axes - prev_axes, corner)
                )
                stance_vel = -np.mean(foot_delta[stable], axis=0) / dt
                gain = -np.expm1(-dt / 0.020)
                corrected_vel = predicted_vel + gain * (stance_vel - predicted_vel)
            imu_pos += 0.5 * (velocity + corrected_vel) * dt
            velocity = corrected_vel
        output = np.concatenate(
            (imu_pos - rot @ imu_offset, attitude.as_quat(scalar_first=True))
        )
        prev_centers, prev_axes = centers, axes
        prev_time, prev_gyro, prev_accel, prev_support = (
            time,
            gyro.copy(),
            accel.copy(),
            support.copy(),
        )


def contact_switches(loads):
    active = np.zeros(2, dtype=bool)
    out = np.empty_like(loads, dtype=bool)
    for i, load in enumerate(loads):
        active = np.where(active, load > 10.0, load >= 35.0)
        out[i] = active
    return out
