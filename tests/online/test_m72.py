from types import SimpleNamespace

import torch

from research_a.online.multisupport import (
    HORIZON,
    future_labels,
    future_loss,
    transfers,
)


def test_swaps():
    left = torch.tensor([180.0, 0.0])
    right = left.flip(0)
    prefix = left.repeat(1, 3, 1)
    load = torch.zeros(1, 72, 2)
    load[:, 1:3] = right
    load[:, 5:11] = right
    load[:, 14:20] = left
    load[:, 69:] = right
    expected = [[0, 5, 1], [0, 14, 0], [0, 69, 1]]
    assert transfers(prefix, load).nonzero().tolist() == expected
    assert transfers(prefix.flip(-1), load.flip(-1)).equal(
        transfers(prefix, load).flip(-1)
    )


def test_ring_censor_and_gradient():
    n = 80
    d = {
        "episode": torch.zeros(n, 4, dtype=torch.long),
        "impulse_velocity": torch.zeros(n, 4, 3),
        "foot_force": torch.zeros(n, 4, 2, 3),
    }
    d["episode"][8:30, 0] = 1
    d["impulse_velocity"][9, 1, 1] = 2
    d["foot_force"][:, :, 0, 2] = 200
    generation = torch.arange(n)
    generation[:30] += n
    replay = SimpleNamespace(capacity=n, count=110, generation=generation, data=d)
    batch = {
        "start": torch.tensor([70, 70, 70, 30]),
        "env": torch.arange(4),
        "load_prefix": torch.tensor([0.0, 110.0]).repeat(4, 3, 1),
    }
    targets = future_labels(replay, batch)
    assert targets["future_valid"].sum(1).tolist() == [18, 19, 40, 72]
    assert targets["future_event"].sum() == 4
    logits = torch.zeros(4, HORIZON, 4, requires_grad=True)
    future_loss(logits, targets).backward()
    assert logits.grad.isfinite().all()
    assert logits.grad[~targets["future_valid"]].count_nonzero() == 0
    assert logits.grad[0, 17, :2].abs().sum() > 0
    assert logits.grad[0, 16:, 2:].count_nonzero() == 0


def test_new_head_warm_start_and_strict_restore():
    from research_a.online.btp_warm import restore_networks

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def net():
        return torch.nn.Linear(4, 4).to(device)

    model = net()
    model.support_head = torch.nn.Linear(4, 288).to(device)
    policy = SimpleNamespace(actor=net(), ema=net(), critic=net())
    depth = SimpleNamespace(predictor=net(), btp=net())
    state = {
        name: net().cpu().state_dict()
        for name in ("model", "actor", "critic", "ema", "btp", "fpm")
    }
    state["config"] = {}
    initial = model.support_head.weight.detach().clone()
    restore_networks(state, model, policy, depth)
    torch.testing.assert_close(model.support_head.weight, initial)
    state["config"]["wm_multi_support"] = True
    import pytest

    with pytest.raises(RuntimeError, match="support_head"):
        restore_networks(state, model, policy, depth)


def test_second_and_third_transfer_supervision():
    prefix = torch.tensor([150.0, 0.0]).repeat(1, 3, 1)
    load = prefix[:, :1].repeat(1, HORIZON, 1)
    load[:, 7:24] = load[:, 52:] = torch.tensor([0.0, 150.0])
    batch = {
        "future_share": load / 150,
        "future_event": transfers(prefix, load),
        "future_valid": torch.ones(1, HORIZON, dtype=torch.bool),
    }
    logits = torch.zeros(1, HORIZON, 4, requires_grad=True)
    loss = torch.compile(future_loss, backend="eager", fullgraph=True)(logits, batch)
    loss.backward()
    for tick, foot in [(7, 1), (24, 0), (52, 1)]:
        assert logits.grad[0, tick, foot + 2] < 0
        assert logits.grad[0, tick, 3 - foot] > 0
        assert logits.grad[0, tick, foot] < logits.grad[0, tick + 3, foot] < 0
