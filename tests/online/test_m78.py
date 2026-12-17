import torch

from research_a.online.paired_response import (
    anchored,
    difference,
    features,
    objective,
    scales,
)


def test_response_channels():
    v = torch.zeros(3, 2, 4, 35)
    v[:, 0, :, 6:12] = 3
    v[:, 0, :, 12:18] = 1
    w = torch.zeros(3, 2, 4, 2, 6)
    w[:, 0, :, 0, 2] = 10
    w[:, 0, :, 1, 2] = 3
    w[:, 1, :, 0, 2] = 2
    mat = torch.zeros(3, 3, 35)
    mat[:, 0, 6] = 2
    f = features(v, w, mat)
    assert (difference(f["relative"]) == 2).all()
    assert (difference(f["transfer"]) == 5).all()
    assert (difference(f["momentum"])[..., 0] == 6).all()
    assert objective(f, f, scales(f), True).item() == 0


def test_paired_supervision_separates_response_and_center():
    y = torch.tensor([[[[1.0]], [[-1.0]]]])
    truth = {"x": y}
    center = {"x": y.mean(1)}
    scale = scales(truth)
    for offset in [0.0, 0.5]:
        pred = {"x": (y + offset).requires_grad_()}
        assert torch.equal(
            objective(pred, truth, scale, True), objective(pred, truth, scale, False)
        )
        assert (anchored(pred, truth, scale, center) > 0).item() == (offset > 0.0)
    x = torch.zeros_like(y, requires_grad=True)
    loss = anchored({"x": x}, truth, scale, center)
    loss.backward()
    assert x.grad[0, 0] < 0 and x.grad[0, 1] > 0
    flipped = {"x": y.flip(1)}
    assert torch.equal(anchored({"x": x.flip(1)}, flipped, scale, center), loss)
