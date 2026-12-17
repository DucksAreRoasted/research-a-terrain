from types import SimpleNamespace

import torch

from research_a.online import action_support as support


def test_actions_and_shares_censored_together():
    n = 80
    d = {
        "target": torch.arange(n).reshape(n, 1, 1).expand(-1, 2, 29).float(),
        "episode": torch.zeros(n, 2, dtype=torch.long),
        "impulse_velocity": torch.zeros(n, 2, 3),
        "foot_force": torch.zeros(n, 2, 2, 3),
    }
    d["episode"][5:30, 0] = 1
    d["impulse_velocity"][4, 1, 1] = 1
    d["foot_force"][:, :, :, 2] = torch.tensor([200.0, 0.0])
    d["foot_force"][70:74, :, :, 2] = torch.tensor([0.0, 200.0])
    g = torch.arange(n)
    g[:30] += n
    replay = SimpleNamespace(generation=g, data=d, count=110, capacity=n)
    b = {
        "start": torch.tensor([70, 70]),
        "env": torch.arange(2),
        "step": torch.tensor([[10], [10]]),
        "state": torch.zeros(2, 8, 71),
        "previous": torch.zeros(2, 8, 29),
    }
    _, _, actions, share, w, multi = support.sequence(replay, b)
    assert multi == 1
    assert (w > 0).sum(1).tolist() == [15, 14]
    assert actions[0, 14:, 0].eq(4).all() and actions[1, 13:, 0].eq(3).all()
    assert share[w == 0].count_nonzero() == 0
    assert w[0, 4] > w[0, 0] > w[0, 8]
    torch.testing.assert_close(w.sum(), torch.tensor(1.0))


def test_rollout_keeps_state_and_limits_gradient(monkeypatch):
    # A pulse only at tick 1 must affect the last block without teacher forcing.
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.0)

    def fake_step(model, geo, state, action, previous, *, with_force):
        p = state[0] + model(action[:, :1])
        load = torch.stack((p + 100, 100 - p), 1)
        return (p, *state[1:]), None, load

    monkeypatch.setattr(support, "dynamics_step", fake_step)
    raw = torch.zeros(1, 71)
    actions = torch.zeros(1, 72, 29)
    actions[:, 0, 0] = 10
    actions[:, -1, 0] = 1
    w = torch.zeros(1, 72)
    w[:, -1] = 1
    seq = (raw, actions[:, 0], actions, torch.full((1, 72, 2), 0.5), w, None)
    aux = support.ActionSupport(model, None, graph=False)
    loss = aux.compute(seq)
    torch.testing.assert_close(
        loss,
        support.support_loss(torch.tensor([[[111.0, 89.0]]]), seq[3][:, :1], w[:, -1:]),
    )
    assert aux.total[0].item() > 0
    model.weight.grad = torch.full_like(model.weight, 1.0e-6)
    aux.merge()
    torch.testing.assert_close(
        model.weight.grad, torch.full_like(model.weight, 1.1e-6), atol=1e-11, rtol=1e-5
    )
    actions[:, -1, 0] = 0
    assert 0 < aux.compute(seq) < loss
    assert aux.total[0].item() == 0
