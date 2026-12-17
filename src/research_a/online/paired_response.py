"""M7.8 paired changes in physical units; no inference-time modules."""

import torch

from research_a.online.dynamics import predict
from research_a.robots.g1 import CONTROL_DT


def features(vel, impulse, matrix):
    # Same initial configuration on both sides. This isolates the velocity
    # contribution to centroidal angular momentum and drops changes in A(q).
    momentum = vel @ matrix[:, None].transpose(-1, -2)
    return {
        "base": vel[..., :3],
        "angular": vel[..., 3:6],
        "relative": vel[..., 6:12] - vel[..., 12:18],
        "joints": vel[..., 6:],
        "force_impulse": impulse[..., :3].flatten(-2),
        "moment_impulse": impulse[..., 3:].flatten(-2),
        "transfer": impulse[..., 0, 2:3] - impulse[..., 1, 2:3],
        "momentum": momentum,
    }


def forecast(model, geo, b):
    targets = b["target"]
    forces, moments, traj = [], [], []
    predict(
        model,
        geo,
        b["raw"].repeat_interleave(2, 0),
        targets.flatten(0, 1),
        b["prev"].repeat_interleave(2, 0),
        forces=forces,
        moments=moments,
        trajectory=traj,
    )
    vel = torch.stack([torch.cat(x[3:], -1) for x in traj], 1).reshape_as(b["vel"])
    impulse = CONTROL_DT * torch.cat([torch.stack(v, 1) for v in (forces, moments)], -1)
    return features(vel, impulse.reshape_as(b["impulse"]), b["matrix"])


def difference(x):
    return x[:, 0] - x[:, 1]


def scales(truth):
    return {
        k: (
            difference(x).square().mean((0, 1), keepdim=True).sqrt().clamp_min(1e-5),
            x.square().mean((0, 1, 2), keepdim=True).sqrt().clamp_min(1e-4),
        )
        for k, x in truth.items()
    }


def objective(pred, truth, scale, paired):
    terms = []
    for k, y in truth.items():
        delta, absolute = scale[k]
        err = pred[k] - y
        term = (err / absolute).square().mean()
        if paired:
            term = term + torch.nn.functional.smooth_l1_loss(
                difference(err) / delta, torch.zeros_like(err[:, 0])
            )
        terms.append(term)
    return torch.stack(terms).mean()


def anchored(pred, truth, scale, center):
    """Separate odd action response from the even component of a pulse pair."""
    terms = []
    for k, y in truth.items():
        unit = scale[k][0]
        residual = difference(pred[k] - y) / unit
        drift = (pred[k].mean(1) - center[k]) / unit
        terms.append(
            torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual))
            + 0.05 * drift.square().mean()
        )
    return torch.stack(terms).mean()
