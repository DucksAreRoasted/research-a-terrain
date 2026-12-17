import torch

from research_a.online.recovery_split import (
    History,
    SplitController,
    SplitPolicy,
    movement,
)


def test_history_matches_branch_inputs():
    torch.manual_seed(3)
    dq = torch.randn(12, 3, 29)
    load = torch.rand(12, 3, 2) * 1800
    hist = History(3, "cpu")
    for i in range(12):
        h = hist.push(dq[i], load[i])
        if i >= 5:
            expected = movement(dq[i - 4 : i + 1], load[i - 4 : i + 1], load[i - 5 : i])
            torch.testing.assert_close(h, expected.transpose(0, 1).flatten(1))
    torch.testing.assert_close(h[:, -10:-4], dq[-1, :, :6] - dq[-1, :, 6:12])


def test_gate_threshold_independent_of_direction():
    model = SplitPolicy().eval()
    for p in model.parameters():
        p.data.zero_()
    model.threshold.fill_(2.0)
    x = torch.zeros(3, 427)
    model.direction.net[-1].bias.data[3] = 100
    assert model(x).argmax(1).eq(0).all()
    model.gate.net[-1].bias.data.fill_(3.0)
    assert model(x).argmax(1).eq(4).all()
    model.direction.net[-1].bias.data.zero_()
    assert model(x).argmax(1).eq(1).all()


def test_pulse_and_history_are_causal_and_independent():
    model = SplitPolicy().eval()
    for p in model.parameters():
        p.data.zero_()
    model.gate.net[-1].bias.data.fill_(2)
    table = torch.zeros(2, 9, 29)
    table[0, 1] = 1.0
    table[1, 1] = -1.0
    ctl = SplitController(model, table, 2)
    active = torch.tensor([True, False])
    for t in range(24):
        a = ctl.control(
            t,
            torch.zeros(2, 29),
            active,
            torch.ones(2, 29),
            torch.tensor([[1.0, 2.0], [2.0, 1.0]])
            if t <= 5
            else torch.tensor([[2.0, 1.0], [1.0, 2.0]]),
            torch.zeros(2, 377),
        )
        assert (a[0] > 0).all().item() == (13 <= t < 21)
        assert not a[1].any()
    assert ctl.count.tolist() == [1, 0]


def test_captured_history_storage_stays_fixed():
    hist = History(2, "cpu")
    address = hist.buffer.data_ptr()
    for t in range(7):
        hist.push(torch.zeros(2, 12), torch.full((2, 2), float(t)))
        assert hist.buffer.data_ptr() == address
    torch.testing.assert_close(hist.buffer[0, :, 6] * 350, torch.arange(2.0, 7.0))
