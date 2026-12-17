import torch
from torch import nn


def test_routing_endpoints_and_frozen_inputs(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/online")
    )
    from m713_route import Routed, gate

    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.btp_head = nn.Linear(174, 29)

        def encode(self, h, mask, cmd, patch):
            return torch.cat([h[:, -1], cmd, patch], 1)

        def predict(self, x):
            return x[:, :29]

    base = Base()
    progress = nn.Linear(174, 29)
    router = gate()
    nn.init.zeros_(router[-1].weight)
    routed = Routed(
        base, {"progress": progress.state_dict(), "router": router.state_dict()}
    )
    h, cmd, scan = torch.randn(3, 1, 96), torch.randn(3, 3), torch.randn(3, 275)
    x = torch.cat([h[:, 0], cmd, scan[:, 200:]], 1)
    for val, expected in [
        (-100.0, base.btp_head(x)),
        (100.0, progress(x)),
        (0.0, (progress(x) + base.btp_head(x)) / 2),
    ]:
        nn.init.constant_(routed.router[-1].bias, val)
        torch.testing.assert_close(
            routed.mean(h, None, cmd, scan), h[:, 0, :29] + expected
        )
