from types import SimpleNamespace

import torch

from research_a.online.m8 import Viability, joint_input, mirror_motion, push
from research_a.online.replay import OnlineReplay


def test_motion_replay_reset_and_wrap():
    pool = OnlineReplay(2, "cpu", capacity=16)
    h = torch.zeros(2, 5, 10)
    state = torch.zeros(2, 71)
    period = torch.tensor([7, 13])
    for t in range(36):
        step = t % period
        h[step == 0] = 0
        force = torch.full((2, 2), float(t)).masked_fill(step[:, None] == 0, 0.0)
        h = push(h, torch.ones(2, 29) * t, force)
        pool.append(
            state=state,
            next_state=state,
            episode=t // period,
            step=step,
            fallen=step + 1 == period,
            timeout=torch.zeros(2, dtype=torch.bool),
            frame=torch.zeros(2, 96),
            motion_frame=h[:, -1],
        )
        b = pool.read(torch.tensor([t, t]), torch.arange(2), starts_only=True)
        torch.testing.assert_close(b["motion"], h)
        if t % 7 == 0:
            assert not b["motion"][0].any()
        if t % 7 == 1:
            torch.testing.assert_close(h[0, -1, 8:] * 350, force[0])


def test_mirror_commutes_with_movement():
    sign = torch.tensor([1, -1, -1, 1, 1, -1])
    mirror = SimpleNamespace(sign=sign)
    h = torch.zeros(8, 5, 10)
    other = torch.zeros_like(h)
    for _ in range(7):
        v = torch.randn(8, 2, 6)
        force = torch.rand(8, 2) * 500
        h = push(h, v.flatten(1), force)
        other = push(other, (v.flip(1) * sign).flatten(1), force.flip(1))
    torch.testing.assert_close(mirror_motion(h, mirror), other)


def test_frozen_continuation_head_backpropagates_through_load_and_leg_velocity():
    head = Viability().eval().requires_grad_(False)
    v = torch.randn(8, 29, requires_grad=True)
    f = torch.full((8, 2), 250.0, requires_grad=True)
    h = push(torch.zeros(8, 5, 10), v, f)
    x = joint_input(torch.zeros(8, 299), torch.zeros(8, 75), h)
    assert x.shape == (8, 424)
    head(x).sigmoid().mean().backward()
    assert all(p.grad is None for p in head.parameters())
    assert v.grad.norm() > 0 and f.grad.norm() > 0
    torch.testing.assert_close(v.grad[:, :6], -v.grad[:, 6:12])
