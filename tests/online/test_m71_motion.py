from types import SimpleNamespace

import torch

from research_a.online.contact_objective import (
    motion_terms,
    replay_prefix,
    support_events,
)


def test_ring_and_reset():
    data = torch.zeros(6, 2, 2, 3)
    data[..., 2] = torch.arange(6)[:, None, None]
    replay = SimpleNamespace(data={"foot_force": data}, capacity=6)
    batch = {
        "step": torch.tensor([[6], [0]]),
        "env": torch.tensor([0, 1]),
        "start": torch.tensor([7, 7]),
    }
    prefix = replay_prefix(replay, batch)
    torch.testing.assert_close(prefix[0, :, 0], torch.tensor([4.0, 5.0, 0.0]))
    strike, _ = support_events(prefix, torch.full((2, 8, 2), 120.0))
    assert strike[0, 0].all() and not strike[1].any()


def test_sustained_transfer_and_gradient():
    prev = torch.tensor([[[0.0, 300.0]]]).expand(1, 3, 2)
    force = torch.zeros(1, 8, 2, 3)
    force[:, :3, :, 2] = torch.tensor([220.0, 80.0])
    predicted = force.clone()
    predicted[:, :3, :, 2] = torch.tensor([100.0, 200.0])
    predicted.requires_grad_()
    _, transfer = support_events(prev, force[..., 2])
    assert transfer.sum() == 1 and transfer[0, 0, 0]
    err = torch.zeros(1, 8, 70)
    loss = motion_terms(predicted, force, err, prev, transfer=True)["transfer_loss"]
    loss.backward()
    assert loss > 0 and (predicted.grad[0, :3, 0, 2] < 0).all()
    assert (predicted.grad[0, :3, 1, 2] > 0).all()
    assert not predicted.grad[0, 3:].any()
    force[0, 1, 0, 2] = 50
    assert not support_events(prev, force[..., 2])[1].any()


def test_machine_compiled_mirror():
    prev = torch.tensor([[[0.0, 300.0]]]).expand(1, 3, 2)
    measured = torch.zeros(1, 8, 2, 3)
    measured[:, :3, :, 2] = torch.tensor([230.0, 70.0])
    pred = measured.clone()
    pred[:, :, 1, 2] += 20
    err = torch.zeros(1, 8, 70)
    fn = torch.compile(motion_terms, backend="eager", fullgraph=True)
    actual = fn(pred, measured, err, prev, transfer=True)
    mirrored = motion_terms(
        pred.flip(2), measured.flip(2), err, prev.flip(2), transfer=True
    )
    torch.testing.assert_close(actual, mirrored)
