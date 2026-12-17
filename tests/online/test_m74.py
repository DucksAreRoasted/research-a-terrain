from types import SimpleNamespace

import pytest
import torch

from research_a.online import feedback_support as fb


class Actor(torch.nn.Module):
    single_frame = True

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()), requires_grad=False)

    def mean(self, h, mask, cmd, scan):
        # Depend on feedback through body velocity, and on both shared inputs.
        return (self.scale * h[:, -1, 3:4] + cmd[:, :1] + scan[:, :1]).expand(-1, 29)

    def transform(self, x):
        return x


def batch():
    state = torch.zeros(2, 9, 71)
    state[:, :, 3] = 1
    return {
        "state": state,
        "target": torch.zeros(2, 8, 29),
        "previous": torch.zeros(2, 8, 29),
        "command": torch.zeros(2, 8, 3),
        "feedback_scan": torch.zeros(2, 8, 5),
        "foot_force": torch.zeros(2, 8, 2, 3),
        "impulse_velocity": torch.zeros(2, 8, 3),
    }


def test_feedback_gradients_and_state_alignment(monkeypatch):
    actor = Actor()
    model = torch.nn.Linear(1, 1, bias=False)
    model.y_scale = torch.ones(70)
    model.weight.data.zero_()
    joints = SimpleNamespace(
        default=torch.zeros(29),
        targets=lambda a: a,
        lower=torch.full((29,), -2.0),
        upper=torch.full((29,), 2.0),
    )
    actions = []

    def step(model, geo, state, action, previous, *, with_force):
        actions.append(action)
        p, r, q, v, w, dq = state
        next_v = v + model.weight + action[:, :1]
        return (p, r, q, next_v, w, dq), None, v.new_zeros(len(v), 2, 3)

    monkeypatch.setattr(fb, "dynamics_step", step)
    data = batch()
    data["target"][:] = 0.0
    data["command"][:, :, 0] = 0.12
    data["feedback_scan"][:, :, 0] = 0.05
    terms = fb.feedback_terms(model, None, actor, joints, *fb.feedback_inputs(data, 2))
    assert not terms.any()
    model.weight.data.fill_(0.001)
    actions.clear()
    terms = fb.feedback_terms(model, None, actor, joints, *fb.feedback_inputs(data, 2))
    assert not actions[0].any()
    assert actions[2][0, 0] > actions[1][0, 0] > 0
    terms[1].backward()
    assert model.weight.grad.isfinite().all() and model.weight.grad.abs().sum() > 0
    assert actor.scale.grad is None
    actor.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        fb.FeedbackSupport(model, None, actor, joints)


def test_future_impulse_masks_all_following_ticks():
    data = batch()
    data["impulse_velocity"][0, 3, 0] = 1
    data["impulse_velocity"][1, 0, 2] = 1
    assert fb.feedback_inputs(data, 2)[-1].sum(1).tolist() == [3, 8]
