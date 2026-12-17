"""Flat G1 dynamics in the 264-input, 72-output Research A representation."""

import gc

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from research_a.models.one_step import DynamicsMLP
from research_a.models.rollout import (
    LegKinematics,
    advance,
    expmap,
    heading,
    mv,
    unpack,
)
from research_a.online.replay import HORIZON
from research_a.robots.g1 import FEET_NAMES

SOLE_HALF = (0.093, 0.04)


class FlatGeometry(LegKinematics):
    def __init__(self, model, device, *, dtype=torch.float32):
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
            return torch.as_tensor(a, device=device, dtype=dtype)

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
        self.site_offset = tensor(offsets.copy())
        for i, name in enumerate(FEET_NAMES):
            capsule = model.geom(name + "1_collision")
            offsets[i, 2] = capsule.pos[2] - capsule.size[0]
        self.bottom = tensor(offsets)

    def sole_gap(self, foot, orient):
        return foot[..., 2] - (
            orient[..., 2, 0].abs() * SOLE_HALF[0]
            + orient[..., 2, 1].abs() * SOLE_HALF[1]
        )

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


class ForceDynamics(DynamicsMLP):
    """Keep forward() and the state codec unchanged. Forces are in world-frame N."""

    def __init__(self, widths=(1024, 1024, 1024)):
        super().__init__(widths)
        self.force_head = torch.nn.Linear(widths[-1], 6)

    def forward_full(self, x):
        hidden = (x - self.x_mean) / self.x_scale
        for layer in self.net[:-1]:
            hidden = layer(hidden)
        out = self.net[-1](hidden)
        force = self.force_head(hidden).unflatten(-1, (2, 3)) * 100.0
        return out[..., :70] * self.y_scale + self.y_mean, out[..., 70:72], force


class ContactDynamics(DynamicsMLP):
    """Flat-ground specialization of TGI's generalized contact wrench model."""

    def __init__(self, widths=(1024, 1024, 1024), *, inputs=264):
        super().__init__(widths, inputs=inputs)
        # 70 free increments, 7 wrench parameters per sole, and a learned
        # response to 6 floating-base and 12 leg generalized forces.
        self.net[-1] = torch.nn.Linear(widths[-1], 70 + 14 + 70 * 18)
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.register_buffer(
            "moment_arm", torch.tensor([SOLE_HALF[1], SOLE_HALF[0], 0.02])
        )

    def forward(
        self, state, geo, target, previous, *, extra_force=None, return_moment=False, support=None
    ):
        x = geo.features(state, target, previous)
        features = (x - self.x_mean) / self.x_scale
        if support is None:
            output = self.net(features)
        else:
            for layer in self.net[:-1]:
                features=layer(features)
            support.append(self.support_head(features))
            output=self.net[-1](features)
        free, sole, response = output.split((70, 14, 70 * 18), -1)
        sole = sole.unflatten(-1, (2, 7))
        p, r, q = state[:3]
        rot = geo.rest @ expmap(q[:, :12].reshape(-1, 2, 6, 1) * geo.axis)
        foot, orient = p[:, None], r[:, None]
        origins, axes = [], []
        for j in range(6):
            foot = foot + mv(orient, geo.pos[:, j])
            origins.append(foot)
            axes.append(mv(orient, geo.axis[:, j]))
            orient = orient @ rot[:, :, j]
        foot = foot + mv(orient, getattr(geo, "contact_offset", geo.bottom))
        gap = geo.sole_gap(foot, orient)
        loaded = torch.sigmoid((0.04 - gap) / 0.01) * sole[..., 0].sigmoid()
        normal = loaded * F.softplus(sole[..., 1]) * 100
        lateral = sole[..., 2:4]
        norm = (lateral.square().sum(-1, keepdim=True) + 1e-8).sqrt()
        tangential = lateral * (norm.tanh() / norm)
        force = mv(
            heading(r)[:, None],
            torch.cat((normal[..., None] * tangential, normal[..., None]), -1),
        )
        moment = mv(orient, normal[..., None] * self.moment_arm * sole[..., 4:7].tanh())
        if extra_force is not None:
            force = force + extra_force
        base_moment = (torch.linalg.cross(foot - p[:, None], force) + moment).sum(1)
        lever = foot[:, :, None] - torch.stack(origins, 2)
        torque = (
            (
                (
                    torch.linalg.cross(lever, force[:, :, None].expand_as(lever))
                    + moment[:, :, None]
                )
                * torch.stack(axes, 2)
            )
            .sum(-1)
            .flatten(1)
        )
        wrench = torch.cat(
            (
                mv(r.mT, force.sum(1)) / 350,
                mv(r.mT, base_moment) / 100,
                torque / 50,
            ),
            -1,
        )
        normalized = free + mv(response.unflatten(-1, (70, 18)), wrench)
        delta = normalized * self.y_scale + self.y_mean
        logits = torch.logit(loaded.clamp(1e-5, 1 - 1e-5))
        if return_moment:
            return delta, logits, force, moment
        return delta, logits, force


def dynamics_step(model, geo, state, target, previous, *, with_force=False):
    if isinstance(model, ContactDynamics):
        delta, logits, force = model(state, geo, target, previous)
        out = torch.cat((delta, logits), -1)
    else:
        features = geo.features(state, target, previous)
        force = None
        if with_force:
            delta, logits, force = model.forward_full(features)
            out = torch.cat((delta, logits), -1)
        else:
            out = model(features)
    return advance(state, out[:, :70]), out, force


def predict(
    model,
    geo,
    initial,
    targets,
    previous,
    *,
    forces=None,
    trajectory=None,
    moments=None,
    support=None,
):
    state = unpack(initial)
    outputs = []
    for target in targets.unbind(1):
        if support is not None and not support:
            delta, logits, force = model(state, geo, target, previous, support=support)
            out = torch.cat((delta, logits), -1)
            state = advance(state, delta)
        elif moments is None:
            state, out, force = dynamics_step(
                model, geo, state, target, previous, with_force=forces is not None
            )
        else:
            delta, logits, force, moment = model(
                state, geo, target, previous, return_moment=True
            )
            moments.append(moment)
            out = torch.cat((delta, logits), -1)
            state = advance(state, delta)
        if forces is not None:
            forces.append(force)
        outputs.append(out)
        if trajectory is not None:
            trajectory.append(state)
        previous = target
    return torch.stack(outputs, 1), state


def rotation_residual(rotation):
    """Principal rotation vector, including small angles and near-half-turns."""
    x, y, z = rotation.diagonal(dim1=-2, dim2=-1).unbind(-1)
    trace = x + y + z
    diagonal = torch.stack(
        (1 + trace, 1 + 2 * x - trace, 1 + 2 * y - trace, 1 + 2 * z - trace), -1
    )
    wx = rotation[..., 2, 1] - rotation[..., 1, 2]
    wy = rotation[..., 0, 2] - rotation[..., 2, 0]
    wz = rotation[..., 1, 0] - rotation[..., 0, 1]
    xy = rotation[..., 0, 1] + rotation[..., 1, 0]
    xz = rotation[..., 0, 2] + rotation[..., 2, 0]
    yz = rotation[..., 1, 2] + rotation[..., 2, 1]
    # Each row is 4 q_i * q. Choose the largest diagonal to avoid 0/0.
    a, b, c, d = diagonal.unbind(-1)
    rows = torch.stack(
        [
            torch.stack(row, -1)
            for row in (
                (a, wx, wy, wz),
                (wx, b, xy, xz),
                (wy, xy, c, yz),
                (wz, xz, yz, d),
            )
        ],
        -2,
    )
    index = diagonal.argmax(-1, keepdim=True)[..., None].expand_as(rows[..., :1, :])
    q = F.normalize(rows.gather(-2, index).squeeze(-2), dim=-1)
    q = torch.where(q[..., :1] < 0, -q, q)
    length = q[..., 1:].norm(dim=-1, keepdim=True)
    factor = torch.where(
        length < 1e-6,
        2 + length.square() / 3,
        2 * torch.atan2(length, q[..., :1]) / length.clamp_min(1e-12),
    )
    return q[..., 1:] * factor


def successor_residual(trajectory, labels):
    """Predicted minus measured successor in the measured heading/body frames."""
    p, r, q, v, w, dq = unpack(labels.flatten(0, 1))
    ph, rh, qh, vh, wh, dqh = (
        torch.stack(parts, 1).flatten(0, 1) for parts in zip(*trajectory, strict=True)
    )
    # Raw MuJoCo angular velocities use their respective body's axes.
    rotation = r.mT @ rh
    error = torch.cat(
        (
            mv(heading(r).mT, ph - p),
            rotation_residual(rotation),
            mv(r.mT, vh - v),
            mv(rotation, wh) - w,
            qh - q,
            dqh - dq,
        ),
        -1,
    )
    return error.reshape(*labels.shape[:2], 70)


def objective(
    model,
    geo,
    batch,
    *,
    diagnostics=None,
    error_target="delta",
    contact_joint=False,
    contact_variant="joint",
    teacher=None,
    motion="off",
):
    states = batch["state"]
    if states.shape[1:] != (HORIZON + 1, 71) or batch["target"].shape != (
        len(states),
        HORIZON,
        29,
    ):
        raise ValueError("Expected nine states and eight controls")
    forces = [] if isinstance(model, (ForceDynamics, ContactDynamics)) else None
    if error_target not in ("delta", "delta_floor", "successor"):
        raise ValueError(f"Unknown dynamics objective {error_target}")
    if motion not in ("off", "relative", "transfer", "multi") or (
        contact_joint and motion != "off"
    ):
        raise ValueError("Choose one contact supervision mode")
    if (contact_joint or motion != "off") and (
        not isinstance(model, ContactDynamics) or error_target != "successor"
    ):
        raise ValueError(
            "Joint contact labels require ContactDynamics and successor loss"
        )
    support = [] if motion=="multi" else None
    moments = [] if contact_joint else None
    trajectory = [] if error_target == "successor" else None
    out, end = predict(
        model,
        geo,
        states[:, 0],
        batch["target"],
        batch["previous"][:, 0],
        forces=forces,
        trajectory=trajectory,
        moments=moments,
        support=support,
    )
    error = (
        out[:, :, :70] - deltas(states)
        if trajectory is None
        else successor_residual(trajectory, states[:, 1:])
    )
    scale = model.y_scale
    if error_target != "delta":
        # Construct on device so eager CUDA graph capture needs no host copy.
        floor = torch.cat(
            [
                scale.new_full((n,), minimum)
                for n, minimum in (
                    (3, 0.003),
                    (3, 0.005),
                    (3, 0.02),
                    (3, 0.05),
                    (29, 0.003),
                    (29, 0.05),
                )
            ]
        )
        scale = torch.maximum(scale, floor)
    mse = (error / scale).square().mean()
    bce = F.binary_cross_entropy_with_logits(
        out[:, :, 70:], batch["next_contact"].float()
    )
    loss = mse + 0.5 * bce
    if forces is not None:
        predicted = torch.stack(forces, 1)
        actual = batch["foot_force"]
        if predicted.shape != actual.shape:
            raise ValueError(
                "Expected one world-frame XYZ vector per timestep and foot"
            )
        force_loss = (
            F.smooth_l1_loss(predicted / 100, actual / 100, reduction="none")
            .sum(-1)
            .mean()
        )
        loss = loss + 0.5 * force_loss
        if motion != "off":
            from research_a.online.contact_objective import motion_terms

            terms = motion_terms(
                predicted,
                actual,
                error,
                batch["load_prefix"],
                transfer=motion in ("transfer","multi"),
            )
            if support is not None:
                from research_a.online.multisupport import future_loss
                terms["future_loss"]=future_loss(support[0],batch)
            loss = loss + sum(terms.values())
            if diagnostics is not None:
                diagnostics.update({k: v.detach().item() for k, v in terms.items()})
        if contact_joint:
            from research_a.online.contact_objective import joint_terms

            terms = joint_terms(
                predicted,
                torch.stack(moments, 1),
                error,
                batch["impulse"],
                batch["strike"],
                variant=contact_variant,
                risk=batch.get("risk"),
            )
            if teacher is not None:
                # Compare multi-step successors in the same measured coordinate frame.
                with torch.no_grad():
                    path = []
                    predict(
                        teacher,
                        geo,
                        states[:, 0],
                        batch["target"],
                        batch["previous"][:, 0],
                        trajectory=path,
                    )
                    reference = successor_residual(path, states[:, 1:])
                terms["retention_loss"] = (
                    0.5 * ((error - reference) / scale).square().mean()
                )
            loss = loss + sum(terms.values())
            if diagnostics is not None:
                diagnostics.update({k: v.detach().item() for k, v in terms.items()})
        if diagnostics is not None:
            error = predicted.detach() - actual
            hits = predicted.detach().norm(dim=-1) > 450
            labels = actual.norm(dim=-1) > 450
            diagnostics.update(
                force_loss=force_loss.detach().item(),
                force_error_n=error.norm(dim=-1).mean().item(),
                force_z_mae_n=error[..., 2].abs().mean().item(),
                impact_labels=labels.sum().item(),
                impact_predictions=hits.sum().item(),
                impact_hits=(hits & labels).sum().item(),
                impact_f1=(
                    2 * (hits & labels).sum() / (hits.sum() + labels.sum()).clamp_min(1)
                ).item(),
            )
    return loss, mse, bce, out, end


def new_model(device, config=None):
    config = config or {}
    from research_a.online.wm_terrain import WIDTH, versions

    encoding, contact = versions(config)
    if config.get("contact_impulse"):
        model = ContactDynamics(inputs=128 + WIDTH[encoding])
        if config.get("wm_multi_support"):
            from research_a.online.multisupport import CHANNELS,HORIZON
            model.support_head=torch.nn.Linear(model.net[-1].in_features,CHANNELS*HORIZON)
        if config.get("tgi_cold"):
            from research_a.online.normalization import RunningNorm

            model.input_stats = RunningNorm(model.x_mean.numel())
            model.delta_stats = RunningNorm(70)
        return model.to(device)
    if (encoding, contact) != ("legacy", "legacy"):
        raise ValueError("G1 terrain requires contact dynamics")
    cls = ForceDynamics if config.get("force_head") else DynamicsMLP
    return cls((1024, 1024, 1024)).to(device)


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


def training_losses(model, geo, batch, *, error_target="delta", motion="off"):
    loss, mse, bce, _, _ = objective(
        model, geo, batch, error_target=error_target, motion=motion
    )
    return loss, mse.detach(), bce.detach()


def update(model, geo, opts, batch, *, loss_fn=training_losses, cuda_graph=False, auxiliary=None):
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    # Triton finalizers can attempt to unload CUDA modules if cyclic GC
    # runs during graph capture. Preserve the caller's GC setting.
    restore_gc = cuda_graph and gc.isenabled()
    if restore_gc:
        gc.disable()
    try:
        if cuda_graph:
            # Each minibatch consumes its own graph outputs before the next call.
            torch.compiler.cudagraph_mark_step_begin()
        loss, mse, bce = loss_fn(model, geo, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite rollout loss")
        loss.backward()
    finally:
        if restore_gc:
            gc.enable()
    if auxiliary is not None:
        auxiliary.merge()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    for opt in opts:
        opt.step()
    return torch.stack((loss.detach(), mse.detach(), bce.detach(), norm))
