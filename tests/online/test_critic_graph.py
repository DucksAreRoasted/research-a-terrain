import copy

import pytest
import torch
from torch import nn

from research_a.online.critic_graph import CriticGraph
from research_a.online.normalization import RunningNorm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_critic_graph_matches_twenty_updates_and_rejects_nan():
    torch.manual_seed(109)
    base = nn.Sequential(RunningNorm(189), nn.Linear(189, 512), nn.ELU(),
                         nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 1)).cuda()
    other = copy.deepcopy(base)
    eager, capture = [torch.optim.Adam(model.parameters(), lr=2e-4) for model in (base, other)]
    graph = None
    for i in range(3):
        x = torch.randn(256, 189, device="cuda")
        y = torch.randn(256, device="cuda") * 30
        base[0].update(x)
        other[0].update(x)
        for opt in (eager, capture):
            opt.param_groups[0]["lr"] = 2e-4 / (i + 1)
        rng = torch.cuda.get_rng_state()
        for _ in range(5):
            for ids in torch.randperm(len(y), device=y.device).chunk(4):
                eager.zero_grad(set_to_none=True)
                loss = (base(x[ids]).squeeze(-1) - y[ids]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(base.parameters(), 1., error_if_nonfinite=True)
                eager.step()
        torch.cuda.set_rng_state(rng)
        if graph is None:
            graph = CriticGraph(x, y)
        value = graph.update(other, capture, x, y, 5)
        torch.testing.assert_close(value, loss, atol=0, rtol=0)
        torch.testing.assert_close(other.state_dict(), base.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(capture.state_dict(), eager.state_dict(), atol=0, rtol=0)
    with pytest.raises(FloatingPointError):
        graph.update(other, capture, x, y.fill_(float("nan")), 5)
    torch.testing.assert_close(other.state_dict(), base.state_dict(), atol=0, rtol=0)
