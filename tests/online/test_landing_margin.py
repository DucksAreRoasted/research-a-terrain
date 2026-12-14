"""Ablations for support margins and post-contact actor credit."""
import pytest
import torch

from research_a.online.course_reward import support_margin_cost
from research_a.online.policy import flat_returns
from scripts.online.train_terrain_wm import parse_training_args


def test_padding_cost_and_early_stance_weight():
    heights = torch.zeros(4, 2, 35)
    heights[:, 0, :10] = -.12
    contact = torch.tensor([[1., 0.]]).repeat(4, 1).requires_grad_()
    age = torch.tensor([0, 2, 7, 8])[:, None].expand(-1, 2)
    cost = support_margin_cost(heights, contact, age)
    assert cost[1] > 0 and not cost.requires_grad
    torch.testing.assert_close(cost / cost[1], torch.tensor([.5, 1., 1., .25]))
    assert not support_margin_cost(heights, 1-contact, age).any()
    assert not support_margin_cost(heights.zero_(), contact, age).any()


def test_margin_moves_heel_away_from_a_riser():
    # Linear interpolation across one 4 cm map cell at the front of a 12 cm step.
    x = torch.tensor(.07, requires_grad=True)
    grid = torch.linspace(-.125, .125, 7).repeat_interleave(5)
    h = .12 * ((grid + x) / .04 + .5).clamp(0, 1)
    cost = support_margin_cost(h[None, None], torch.ones(1, 1), torch.full((1, 1), 3))
    cost.backward()
    assert x.grad < 0


def test_delay_preserves_actor_gradient_and_critic_targets():
    rewards = [torch.ones(3, requires_grad=True) for _ in range(9)]
    values = [torch.zeros(3, requires_grad=True) for _ in range(10)]
    alive = [torch.ones(3)] * 9
    events = [torch.tensor([t in (1, 2), t == 7, False]) for t in range(9)]
    base, targets = flat_returns(rewards, alive, values, events)
    delayed, labels = flat_returns(rewards, alive, values, events, event_delay=5)
    torch.testing.assert_close(labels, targets)
    assert delayed[0] > base[0]
    torch.testing.assert_close(delayed[1], delayed[2])
    delayed.sum().backward()
    assert rewards[6].grad[0] > 0 and rewards[7].grad[0] == 0
    assert values[7].grad[0] > 0 and values[9].grad[1] > 0
    assert rewards[8].grad[2] > 0


def test_cold_ablation_and_legacy_resume(monkeypatch):
    _, args, _ = parse_training_args(["--tgi-cold", "out"])
    assert (args.margin_weight, args.touchdown_delay) == (2., 5)
    state = dict(round=5000, restart=True, config=dict(continuous_course=True, tgi_cold=True),
                 run=dict(from_scratch=True, tgi_cold=True))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: state)
    cmd = ["--resume", "model.pt", "out"]
    _, args, _ = parse_training_args(cmd)
    assert (args.margin_weight, args.touchdown_delay) == (0., 0)
    state["run"].update(margin_weight=1.5, touchdown_delay=3)
    _, args, _ = parse_training_args(cmd)
    assert (args.margin_weight, args.touchdown_delay) == (1.5, 3)
    for w in ("0", "2"):
        for delay in ("0", "5"):
            _, args, _ = parse_training_args(cmd + ["--margin-weight", w, "--touchdown-delay", delay])
            assert (args.margin_weight, args.touchdown_delay) == (float(w), int(delay))
    for opt in (["--touchdown-delay", "32"], ["--margin-weight", "nan"]):
        with pytest.raises(SystemExit):
            parse_training_args(cmd + opt)
