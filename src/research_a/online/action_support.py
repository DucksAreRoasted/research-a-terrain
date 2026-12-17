"""M7.3. Learn support from the same action-conditioned forces used in imagination."""

import torch
import torch.nn.functional as F

from research_a.models.rollout import unpack
from research_a.online.contact_objective import replay_prefix
from research_a.online.dynamics import dynamics_step
from research_a.online.multisupport import HORIZON, future_labels
from research_a.online.replay import HORIZON as BLOCK


@torch.no_grad()
def sequence(replay, batch, size=128):
    # Choose uniformly within the policy's minibatch, including incomplete
    # trajectories. Do not select only windows that survived all 72 ticks.
    n = min(len(batch["start"]), size)
    ids = torch.linspace(
        0, len(batch["start"]) - 1, n, device=batch["start"].device
    ).long()
    b = {k: batch[k][ids] for k in ("start", "env", "step")}
    b["load_prefix"] = replay_prefix(replay, b)
    y = future_labels(replay, b)
    valid = y["future_valid"]
    t = b["start"][:, None] + torch.arange(HORIZON, device=valid.device)
    # Replace unpublished or post-terminal controls before they enter the WM.
    slots = (
        torch.where(valid, t, b["start"][:, None] + valid.sum(1, keepdim=True) - 1)
        % replay.capacity
    )
    targets = replay.data["target"][slots, b["env"][:, None]]
    events = y["future_event"].sum(-1)
    # Emphasize second and later takeovers. Keep low weight between events
    # so predicting constant double support or false switches remains costly.
    emphasis = events * (1 + (events.cumsum(1) >= 2).float())
    weight = valid.float() * (
        1 + 2 * sum(F.pad(emphasis, (k, 2 - k)) for k in range(3))
    )
    weight = weight / weight.sum().clamp_min(1)
    return (
        batch["state"][ids, 0],
        batch["previous"][ids, 0],
        targets,
        y["future_share"],
        weight,
        (events.sum(1) >= 2).float().mean(),
    )


def rollout_block(model, geo, state, previous, targets):
    forces = []
    for action in targets.unbind(1):
        state, _, force = dynamics_step(
            model, geo, state, action, previous, with_force=True
        )
        forces.append(force[..., 2])
        previous = action
    return state, torch.stack(forces, 1)


def support_loss(load, measured, weight):
    normal = load.clamp_min(0)
    share = normal / normal.sum(-1, keepdim=True).clamp_min(100.0)
    error = F.smooth_l1_loss(share / 0.20, measured / 0.20, reduction="none").mean(-1)
    return (weight * error).sum()


def _objective(model, geo, state, prev, actions, share, weight):
    following, load = rollout_block(model, geo, state, prev, actions)
    return support_loss(load, share, weight), tuple(x.detach() for x in following)


class ActionSupport:
    """Carry predicted state through nine blocks. Truncate gradients, never state.

    Private static buffers keep the auxiliary graph independent of compiled
    short rollouts, optimizer zero_grad and asynchronous replay publication.
    """

    def __init__(self, model, geo, graph=True, compile_block=False):
        self.model = model
        self.geo = geo
        self.params = list(model.parameters())
        self.graph = graph
        self.buffers = None
        self.objective = (
            torch.compile(_objective, fullgraph=True, dynamic=False)
            if compile_block
            else _objective
        )

    def _block(self):
        state, prev, actions, share, weight = self.buffers
        loss, following = self.objective(
            self.model, self.geo, state, prev, actions, share, weight
        )
        grads = torch.autograd.grad(loss, self.params)
        with torch.no_grad():
            torch._foreach_add_(self.total, grads)
            self.loss.add_(loss)
            for dst, src in zip(state, following, strict=True):
                dst.copy_(src)
            prev.copy_(actions[:, -1])

    def _init(self, state, prev, actions, share, weight):
        self.buffers = (
            [x.clone() for x in state],
            prev.clone(),
            actions[:, :BLOCK].contiguous().clone(),
            share[:, :BLOCK].contiguous().clone(),
            weight[:, :BLOCK].contiguous().clone(),
        )
        self.total = [torch.zeros_like(p) for p in self.params]
        self.loss = prev.new_zeros(())
        if self.graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._block()
                self.capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.capture, stream=stream):
                    self._block()
            torch.cuda.current_stream().wait_stream(stream)

    def compute(self, seq):
        initial, prev, actions, share, weight, _ = seq
        state = unpack(initial)
        if self.buffers is None:
            self._init(state, prev, actions, share, weight)
        static, prior, a, y, w = self.buffers
        torch._foreach_zero_(self.total)
        self.loss.zero_()
        for dst, src in zip(static, state, strict=True):
            dst.copy_(src)
        prior.copy_(prev)
        for t in range(0, HORIZON, BLOCK):
            a.copy_(actions[:, t : t + BLOCK])
            y.copy_(share[:, t : t + BLOCK])
            w.copy_(weight[:, t : t + BLOCK])
            if self.graph:
                self.capture.replay()
            else:
                self._block()
        return self.loss.clone()

    @torch.no_grad()
    def merge(self):
        # Bound the change to the original update before global grad clipping.
        main = [p.grad for p in self.params]
        base = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(main)))
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(self.total)))
        gain = (0.10 * base / norm.clamp_min(1e-8)).clamp_max(0.05)
        torch._foreach_add_(main, torch._foreach_mul(self.total, gain))
        return gain
