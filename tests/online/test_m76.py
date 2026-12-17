from types import SimpleNamespace

import pytest
import torch

from research_a.online.viability import depth_start, fork_depth, options


def test_sustained_alternation_only():
    z = torch.zeros(48, 6, 2)
    z[:, 0] = 200
    z[:, 1, 0] = 300
    z[::2, 2, 0] = 300
    z[1::2, 2, 1] = 300
    z[:16, 3:, 0] = 250
    z[16:32, 3:, 1] = 250
    z[32:, 3:, 0] = 250
    v = torch.ones(48, 6, 3)
    c = v.clone()
    v[:, 4] = 0
    risk = torch.zeros(48, 6)
    risk[22, 5] = 1
    y = options(z, v, c, risk, 2)
    assert (y[:3] < 0.01).all()
    assert y[3] > 0.8 and y[4] < 0.2 and y[5] < 1e-4
    torch.testing.assert_close(y, options(z.flip(-1), v, c, risk, 2))


def test_branch_owns_exposures_and_preserves_prefix():
    sensor = SimpleNamespace(generation=1, live_slots=90, branch_shape=(8, 8))
    refs = torch.arange(6).view(2, 3).int()
    d = depth_start(sensor, refs, refs.long(), torch.tensor([22, 25]), 32)
    d.offset = 13
    branch = fork_depth(d, 3)
    assert branch.offset == 13
    assert branch.scratch.unique().numel() == branch.scratch.numel()
    assert branch.scratch.min() > d.scratch.max()
    branch.refs[0, 0] = 100
    assert branch.refs[1, 0] == d.refs[0, 0] == 0
    with pytest.raises(ValueError, match="scratch"):
        fork_depth(d, 10)


def test_shared_prefix_matches_independent_values_and_gradients(monkeypatch):
    from research_a.online import viability as v

    monkeypatch.setattr(v, "unpack", lambda x: (x,))
    monkeypatch.setattr(v.btp_routes, "command", lambda state, route, i: route)
    monkeypatch.setattr(v, "frame", lambda state, default, prev: state[0])
    monkeypatch.setattr(v.GpuImaginedDepth, "__call__", lambda self, state, c: None)

    def step(wm, geo, state, target, previous, with_force):
        x = state[0] + target
        # Distinct smooth outcomes from perturbations of the same initial state.
        return (
            (x, torch.eye(3).expand(len(x), 3, 3), x, x, x),
            None,
            x[:, None].expand(-1, 2, -1),
        )

    monkeypatch.setattr(v, "dynamics_step", step)
    monkeypatch.setattr(v, "mv", lambda r, x: x)
    sensor = SimpleNamespace(generation=1, live_slots=90, branch_shape=(8, 8))
    refs = torch.zeros(2, 2, dtype=torch.int32)
    w = torch.tensor(0.02, requires_grad=True)

    def policy(weight):
        return SimpleNamespace(
            mean=lambda obs, *args: weight * obs[:, 0], transform=lambda x: x
        )

    joints = SimpleNamespace(default=None, targets=lambda x: x)
    reward = SimpleNamespace(
        termination=lambda state, soft: state[0][:, 0].sigmoid() * 0.1
    )

    def run(u, pulse=None, split=4, horizon=12):
        d = depth_start(sensor, refs, refs.long(), torch.tensor([0, 0]), horizon)
        root = v.Root(torch.ones(2, 3), torch.zeros(2, 3), torch.zeros(2, 3), d)
        return v.rollout(
            policy(w),
            policy(w.detach()),
            None,
            None,
            joints,
            reward,
            root,
            u,
            split,
            horizon,
            prefix_pulse=pulse,
        )

    u = torch.linspace(-0.3, 0.3, 24).reshape(2, 4, 3)
    shared = run(u)
    single = torch.cat([run(part) for part in u.split(1, dim=1)], 1)
    torch.testing.assert_close(shared, single)
    grad = torch.autograd.grad(shared.mean(), w)[0]
    assert grad.abs() > 1e-4
    torch.testing.assert_close(grad, torch.autograd.grad(single.mean(), w)[0])

    pulse = torch.zeros(2, 3, requires_grad=True)
    with pytest.raises(ValueError, match="eight shared"):
        run(u, pulse)
    base = run(u, pulse, 8, 16)
    torch.testing.assert_close(base, run(u, None, 8, 16))
    g = torch.autograd.grad(base.sum(), pulse)[0]
    assert g.norm() > 0
    delta = g.detach() / g.norm() * 0.001
    actual = (run(u, delta, 8, 16) - run(u, -delta, 8, 16)).sum() / 2
    torch.testing.assert_close(actual, (delta * g).sum(), rtol=0.005, atol=1e-6)
