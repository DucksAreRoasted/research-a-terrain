"""Short-horizon IMU propagation and stance-aided translation in a known start frame."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from research_a.robots.g1 import FEET_NAMES


def estimate(model, time, joints, gyro, accel, support, initial_pose):
    """Only initial_pose is world-referenced. support contains two binary foot switches."""
    fk = mujoco.MjData(model)
    fk.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
    geom_ids = [model.geom(name).id for name in FEET_NAMES]
    imu_offset = model.site("imu_in_pelvis").pos
    attitude = Rotation.from_quat(initial_pose[3:], scalar_first=True)
    imu_pos = initial_pose[:3] + attitude.apply(imu_offset)
    velocity = np.zeros(3)
    poses = np.empty((len(time), 7))
    prev_centers = prev_axes = None
    for i in range(len(time)):
        if i:
            dt = time[i] - time[i-1]
            # MuJoCo's Euler step integrates the updated body rate. Trapezoidal IMU
            # integration also works for offline logs at a different sample rate.
            delta = (gyro[i-1] + gyro[i]) * (.5*dt)
            mid = attitude * Rotation.from_rotvec(.5*delta)
            attitude = attitude * Rotation.from_rotvec(delta)
            # The control switches at the previous sample, so use the observed
            # acceleration as a sampled signal, not the solver's exact increment.
            acc_world = mid.apply(.5*(accel[i-1]+accel[i])) + model.opt.gravity
            predicted_vel = velocity + dt*acc_world
        rot = attitude.as_matrix()
        fk.qpos[7:] = joints[i]
        mujoco.mj_kinematics(model, fk)
        centers = (fk.geom_xpos[geom_ids] - imu_offset) @ rot.T
        axes = rot @ fk.geom_xmat[geom_ids].reshape(2, 3, 3)
        if i:
            stable = support[i-1] & support[i]
            corrected_vel = predicted_vel
            if np.any(stable):
                # Approximate the material point supporting each rolling sole by
                # its lowest box corner. Use THAT SAME point at both instants.
                corner = -np.sign(axes[:, 2, :]) * model.geom_size[geom_ids]
                foot_delta = centers - prev_centers + np.einsum("fij,fj->fi", axes-prev_axes, corner)
                stance_vel = -np.mean(foot_delta[stable], axis=0)/dt
                gain = -np.expm1(-dt/.020)
                corrected_vel = predicted_vel + gain*(stance_vel-predicted_vel)
            imu_pos += .5*(velocity+corrected_vel)*dt
            velocity = corrected_vel
        poses[i, :3] = imu_pos - rot @ imu_offset
        poses[i, 3:] = attitude.as_quat(scalar_first=True)
        prev_centers, prev_axes = centers, axes
    return poses


def contact_switches(loads):
    active = np.zeros(2, dtype=bool)
    out = np.empty_like(loads, dtype=bool)
    for i, load in enumerate(loads):
        active = np.where(active, load > 10., load >= 35.)
        out[i] = active
    return out
