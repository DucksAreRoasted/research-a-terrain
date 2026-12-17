import math
from types import SimpleNamespace

import torch

from research_a.models.rollout import expmap
from research_a.online import replay_adjoint as adj


def test_rotation_transport_is_right_multiplication():
    r = expmap(torch.tensor([[0.1, 0.5, -0.2]], dtype=torch.double)).requires_grad_()
    goal = expmap(torch.tensor([[-0.3, 0.1, 0.5]], dtype=torch.double))
    out = adj.transport((r, r), (goal, goal))
    for y in out:
        torch.testing.assert_close(y, goal)
    g = torch.autograd.grad(out[1].sum(), r)[0]
    torch.testing.assert_close(g, torch.ones_like(r) @ (goal.mT @ r.detach()))


def test_adjoint_equals_full_derivative_for_linear_closed_loop(monkeypatch):
    # Linear dynamics make the fixed transition defects zero. Compare
    # the reverse recursion against an independent full-trajectory derivative.
    steps = 12
    x = torch.zeros(steps, 2, 71, dtype=torch.double)
    x[:, :, 3] = 1
    bad = torch.zeros(steps, 2, 1, dtype=torch.bool)
    bad[3, 0] = True
    bad[9, 1] = True
    u = x.new_zeros(steps, 2, 3)
    record = {"raw": x, "nxt": x, "target": u, "bad": bad, "cmd": u, "scan": u}
    actor = SimpleNamespace(mean=lambda obs, *_: obs[:, 0], transform=lambda a: a)
    reward = SimpleNamespace(
        termination=lambda s, soft: sum(v.flatten(1).sum(1) for v in s)
    )
    joints = SimpleNamespace(default=None, targets=lambda a: a)
    monkeypatch.setattr(adj, "frame", lambda s, _, p: 0.2 * s[0] + 0.3 * p)

    def step(wm, geo, state, a, prev):
        return (0.8 * state[0] + a + 0.1 * prev, *state[1:]), None, None

    monkeypatch.setattr(adj, "dynamics_step", step)
    g, err = adj.local_gradient(
        actor, None, None, joints, reward, record, u[0], 8, u[0]
    )
    early = torch.zeros_like(u[0], requires_grad=True)
    p = prev = u[0]
    cost = 0
    for i in range(steps):
        a = 0.2 * p + 0.3 * prev
        if i < 8:
            a = a + early * math.sin(math.pi * (i + 1) / 9)
        p = 0.8 * p + a + 0.1 * prev
        prev = a
        if i <= 3:
            cost -= p[0].sum()
        if i <= 9:
            cost -= p[1].sum()
    torch.testing.assert_close(g, torch.autograd.grad(cost, early)[0])
    assert not err
    assert torch.equal(adj.unit_direction(u), u)
    by_step, _ = adj.local_gradient(
        actor,
        None,
        None,
        joints,
        reward,
        record,
        u[0],
        8,
        u[0],
        all_ticks=True,
        stage_utility=lambda s, cmd, cost: -cost,
    )
    weights = torch.sin(torch.arange(1, 9, dtype=u.dtype) * math.pi / 9)
    torch.testing.assert_close(g, (by_step[:8] * weights[:, None, None]).sum(0))
    assert torch.count_nonzero(by_step[4:, 0]) == 0
    assert torch.count_nonzero(by_step[10:, 1]) == 0
