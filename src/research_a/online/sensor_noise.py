"""Training perturbations applied only to measured inputs, never to dynamics labels."""

import math

import torch
from torch.nn.functional import normalize

from research_a.models.rollout import expmap

TRANSLATION_M = 0.005
ROTATION_DEG = 0.5
GRAVITY_STD = 0.005
GYRO_STD = 0.01
DEPTH_STD_M = 0.005


def calibration(n, seed, device):
    """One mounting error per simulated robot, shared by all of its exposures."""
    gen = torch.Generator(device=device).manual_seed(seed)
    samples = torch.rand((n, 6), device=device, generator=gen) * 2 - 1
    return (samples[:, :3] * TRANSLATION_M).contiguous(), expmap(
        samples[:, 3:] * math.radians(ROTATION_DEG)
    ).contiguous()


def exposure_keys(env, tick, seed):
    # Pair raw depth samples across physical acquisition, rebuilds and graph replay.
    return torch.stack((env, tick * 65537 + env * 1000003 + seed * 7919), -1).int()


def imu(frame, generator=None, *, paired=False):
    z = torch.randn(
        (len(frame), 6), device=frame.device, dtype=frame.dtype, generator=generator
    )
    if paired:
        z = z[:len(frame)//2].repeat(2, 1)
    gravity = normalize(frame[:, :3] + GRAVITY_STD * z[:, :3], dim=-1)
    omega = frame[:, 6:9] + GYRO_STD * z[:, 3:]
    return torch.cat((gravity, frame[:, 3:6], omega, frame[:, 9:]), -1)
