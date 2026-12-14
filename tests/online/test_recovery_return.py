import pytest
import torch

from research_a.online.policy import flat_returns
from scripts.online.train_terrain_wm import parse_training_args


def test_negative_continuation_guard_retains_value_gradient():
    s = torch.tensor([0.6, 0.6], requires_grad=True)
    v = torch.tensor([-3.0, 2.0], requires_grad=True)
    zero = torch.zeros_like(v)
    old, labels = flat_returns([zero], [s], [zero, v])
    assert torch.autograd.grad(old.sum(), s)[0][0] < 0
    new, targets = flat_returns([zero], [s], [zero, v], recovery_weight=0.25)
    torch.testing.assert_close(new, old - 0.25 * (1 - s))
    assert torch.equal(labels, targets)
    ds, dv = torch.autograd.grad(new.sum(), (s, v))
    torch.testing.assert_close(ds, torch.tensor([0.25, 0.25 + 0.99 * 2]))
    torch.testing.assert_close(dv, 0.99 * s)


def test_failure_cost_outlives_touchdown_and_stops_at_first_failure():
    s = torch.ones(32, 3)
    s[10:, 0] = 0
    s[31, 1] = 0
    s.requires_grad_()
    v = torch.zeros(33, 3)
    events = torch.zeros_like(s, dtype=torch.bool)
    events[0] = True
    total, labels = flat_returns(
        torch.zeros_like(s), s, v, events, event_delay=5, recovery_weight=0.25
    )
    torch.testing.assert_close(total, -0.25 * torch.tensor([0.99**10, 0.99**31, 0.0]))
    assert not labels.any()
    total.sum().backward()
    assert s.grad[10, 0] > 0 and not s.grad[11:, 0].any()
    assert s.grad[31, 1] > 0


def test_off_and_resume(monkeypatch):
    def weight(*args):
        return parse_training_args(list(args))[1].recovery_weight

    assert weight("--tgi-cold", "out") == 0
    assert weight("--tgi-cold", "out", "--recovery-weight", ".25") == 0.25
    for x in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            weight("--tgi-cold", "out", "--recovery-weight", x)
    with pytest.raises(SystemExit):
        weight("--from-scratch", "out", "--recovery-weight", ".25")
    state = {
        "round": 8500,
        "restart": True,
        "config": {"continuous_course": True, "tgi_cold": True},
        "run": {"from_scratch": True, "tgi_cold": True},
    }
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: state)
    cmd = ("--resume", "d.pt", "out")
    assert weight(*cmd) == 0
    state["run"]["recovery_weight"] = 0.25
    assert weight(*cmd) == 0.25
    assert weight(*cmd, "--recovery-weight", "0") == 0
