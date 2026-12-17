"""M7.4: isolate the policy feedback caused by errors in predicted proprioception."""

import torch
from torch.nn import functional as F

from research_a.models.rollout import unpack
from research_a.online.action_support import ActionSupport, support_loss
from research_a.online.dynamics import dynamics_step, successor_residual
from research_a.online.policy import frame
from research_a.online.replay import HORIZON


def feedback_inputs(batch, n):
    ids = torch.linspace(
        0, len(batch["state"]) - 1, n, device=batch["state"].device
    ).long()
    valid = batch["target"].new_ones((n, HORIZON))
    if "impulse_velocity" in batch:
        valid[:, 1:] = (
            (batch["impulse_velocity"][ids, 1:] == 0).all(-1).float().cumprod(1)
        )
    return tuple(
        batch[k][ids].detach()
        for k in (
            "state",
            "previous",
            "target",
            "command",
            "feedback_scan",
            "foot_force",
        )
    ) + (valid,)


def policy_target(actor, joints, state, previous, command, scan):
    h = frame(state, joints.default, previous)
    return joints.targets(
        actor.transform(actor.mean(h[:, None], None, command, scan)).clamp(-10, 10)
    )


def feedback_terms(
    model, geo, actor, joints, states, previous, target, command, scan, force, valid
):
    """Same exogenous inputs and exploration residual, different body states.

    The rollout never resets to a measured successor. Measured targets anchor
    the shared exploration term; gradients pass only through predicted states.
    """
    _n, h = target.shape[:2]
    with torch.no_grad():
        teacher = policy_target(
            actor,
            joints,
            unpack(states[:, :-1].flatten(0, 1)),
            previous.flatten(0, 1),
            command.flatten(0, 1),
            scan.flatten(0, 1),
        ).reshape_as(target)
    state = unpack(states[:, 0])
    prev = previous[:, 0]
    controls = []
    trajectory = []
    loads = []
    for k in range(h):
        if k == 0:
            action = target[:, 0]
        else:
            proposed = policy_target(
                actor, joints, state, prev, command[:, k], scan[:, k]
            )
            action = (target[:, k] + (proposed - teacher[:, k])).clamp(
                joints.lower, joints.upper
            )
        state, _, pred = dynamics_step(model, geo, state, action, prev, with_force=True)
        trajectory.append(state)
        controls.append(action)
        loads.append(pred[..., 2])
        prev = action

    def robust(x, w):
        err = F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none").mean(-1)
        return (err * w).sum() / w.sum().clamp_min(1)

    error = successor_residual(trajectory, states[:, 1:])
    motion = robust(error / (model.y_scale.clamp_min(0.005)), valid)
    # Compare executable joint targets, not logits or unclipped actions.
    action_error = (torch.stack(controls, 1) - target)[:, 1:]
    action_loss = robust(action_error / 0.025, valid[:, 1:])
    z = force[..., 2].clamp_min(0)
    share = z / z.sum(-1, keepdim=True).clamp_min(100.0)
    balance = support_loss(
        torch.stack(loads, 1), share, valid / valid.sum().clamp_min(1)
    )
    return torch.stack((motion, action_loss, balance))


class FeedbackSupport(ActionSupport):
    """Share one gradient budget with the 72-tick branch."""

    def __init__(self, model, geo, actor, joints, **kw):
        super().__init__(model, geo, **kw)
        if not actor.single_frame or any(p.requires_grad for p in actor.parameters()):
            raise ValueError("Feedback needs a frozen single-frame actor")
        self.actor = actor
        self.joints = joints
        self.inputs = None

    def _grad(self):
        terms = feedback_terms(
            self.model, self.geo, self.actor, self.joints, *self.inputs
        )
        motion, action, balance = terms.unbind()
        gradients = torch.autograd.grad(
            0.1 * motion + action + 0.25 * balance, self.params
        )
        return terms.detach(), gradients

    def compute_feedback(self, seq, batch):
        value = self.compute(seq)
        args = feedback_inputs(batch, len(seq[0]))
        if self.inputs is None:
            self.inputs = tuple(x.contiguous().clone() for x in args)
            if self.graph:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._grad()
                    self.feedback_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.feedback_graph, stream=stream):
                        self.metrics, self.gradients = self._grad()
                torch.cuda.current_stream().wait_stream(stream)
        for dst, src in zip(self.inputs, args, strict=True):
            dst.copy_(src)
        if self.graph:
            self.feedback_graph.replay()
        else:
            self.metrics, self.gradients = self._grad()
        torch._foreach_add_(self.total, self.gradients)
        return value, self.metrics.clone()
