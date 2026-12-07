"""Flat G1 dynamics in the 264-input, 72-output Research A representation."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from research_a.models.one_step import DynamicsMLP
from research_a.models.rollout import LegKinematics, advance, heading, mv, unpack
from research_a.online.replay import HORIZON
from research_a.robots.g1 import FEET_NAMES


class FlatGeometry(LegKinematics):
    def __init__(self, model, device):
        sites = [model.site(name) for name in FEET_NAMES]
        chains = []
        for site in sites:
            body = int(site.bodyid[0])
            chain = []
            while body != model.jnt_bodyid[0] and body:
                chain.append(body)
                body = model.body_parentid[body]
            if len(chain) != 6:
                raise ValueError("Expected a six-joint leg")
            chains.append(chain[::-1])
        bodies = np.array(chains)
        joints = model.body_jntadr[bodies]
        if (
            not np.array_equal(model.jnt_qposadr[joints].flatten(), np.arange(7, 19))
            or model.jnt_pos[joints].any()
            or model.qpos0[7:19].any()
        ):
            raise ValueError("Unexpected G1 joint layout")

        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=torch.float32)

        self.pos = tensor(model.body_pos[bodies])
        self.axis = tensor(model.jnt_axis[joints])
        self.rest = tensor(
            Rotation.from_quat(
                model.body_quat[bodies].reshape(-1, 4), scalar_first=True
            )
            .as_matrix()
            .reshape(2, 6, 3, 3)
        )
        # Anchor at the named site in XY, at the bottom of the horizontal capsules in Z.
        offsets = np.stack([site.pos for site in sites])
        for i, name in enumerate(FEET_NAMES):
            capsule = model.geom(name + "1_collision")
            offsets[i, 2] = capsule.pos[2] - capsule.size[0]
        self.bottom = tensor(offsets)

    def features(self, state, target, previous):
        p, r, q, v, w, dq = state
        tilt = heading(r).mT @ r
        z = p[:, 2:3]
        feet_z = self.feet(state)[0][:, :, 2]
        # On an infinite horizontal plane all probes are valid, at world z=0.
        h = torch.cat(
            (z, -z.expand(-1, 35), feet_z, -feet_z.repeat_interleave(15, 1)), 1
        )
        return torch.cat(
            (
                tilt[:, :, 0],
                tilt[:, :, 1],
                mv(r.mT, v),
                w,
                q,
                dq,
                target,
                previous,
                h,
                torch.ones_like(h),
            ),
            1,
        )


def deltas(states):
    """Adjacent frame labels. Quaternion logarithm uses the shortest rotation."""
    current = states[:, :-1].reshape(-1, 71)
    following = states[:, 1:].reshape(-1, 71)
    p, r, q, v, w, dq = unpack(current)
    pn, rn, qn, vn, wn, dqn = unpack(following)
    a, b = current[:, 3:4], current[:, 4:7]
    c, d = following[:, 3:4], following[:, 4:7]
    scalar = a * c + (b * d).sum(-1, keepdim=True)
    vector = a * d - c * b - torch.linalg.cross(b, d)
    vector = torch.where(scalar < 0, -vector, vector)
    length = vector.norm(dim=-1, keepdim=True)
    rot = vector * (2 * torch.atan2(length, scalar.abs()) / length.clamp_min(1e-12))
    return torch.cat(
        (
            mv(heading(r).mT, pn - p),
            rot,
            mv(r.mT, vn - v),
            mv(r.mT @ rn, wn) - w,
            qn - q,
            dqn - dq,
        ),
        1,
    ).reshape(len(states), -1, 70)


def predict(model, geo, initial, targets, previous):
    state = unpack(initial)
    outputs = []
    for target in targets.unbind(1):
        out = model(geo.features(state, target, previous))
        state = advance(state, out[:, :70])
        outputs.append(out)
        previous = target
    return torch.stack(outputs, 1), state


def objective(model, geo, batch):
    states = batch["state"]
    if states.shape[1:] != (HORIZON + 1, 71) or batch["target"].shape != (
        len(states),
        HORIZON,
        29,
    ):
        raise ValueError("Expected nine states and eight controls")
    out, end = predict(
        model, geo, states[:, 0], batch["target"], batch["previous"][:, 0]
    )
    mse = ((out[:, :, :70] - deltas(states)) / model.y_scale).square().mean()
    bce = F.binary_cross_entropy_with_logits(
        out[:, :, 70:], batch["next_contact"].float()
    )
    return mse + 0.5 * bce, mse, bce, out, end


def new_model(device):
    return DynamicsMLP((1024, 1024, 1024)).to(device)


@torch.no_grad()
def calibrate(model, geo, batch):
    controls = batch["target"].flatten(0, 1)
    prev = batch["previous"].flatten(0, 1)
    s = unpack(batch["state"][:, :-1].flatten(0, 1))
    model.fit_scales(
        geo.features(s, controls, prev), deltas(batch["state"]).flatten(0, 1)
    )
    # Near-zero tilt channels around standing would amplify tiny integration errors.
    model.x_scale[:6].clamp_min_(0.05)
    model.x_scale[128:196].clamp_min_(0.01)


def optimizers(module, lr=2e-4):
    matrices = [p for p in module.parameters() if p.ndim == 2]
    vectors = [p for p in module.parameters() if p.ndim == 1]
    return (
        torch.optim.Muon(
            matrices, lr=lr, adjust_lr_fn="match_rms_adamw", weight_decay=0.01
        ),
        torch.optim.AdamW(vectors, lr=lr, weight_decay=0),
    )


def update(model, geo, opts, batch):
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    loss, mse, bce, _, _ = objective(model, geo, batch)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite rollout loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    for opt in opts:
        opt.step()
    return torch.stack((loss.detach(), mse.detach(), bce.detach(), norm))
