import numpy as np
import pytest
import torch

pytest.importorskip("pandas")
from research_a.online.policy import flat_returns
from scripts.online.tri_shadow_collect import cutoff, gates
from scripts.online.tri_shadow_report import verify


def test_crossing_is_not_a_superset_of_product():
    old, new = gates(
        torch.tensor([0.2, 0.51, 0.1, 0.5]),
        torch.tensor([0.8, 0.95, 0.5, 0.5]),
        torch.tensor([0.4, 0.9, 0.3, 0.95]),
    )
    assert old.tolist() == [False, True, False, False]
    assert new.tolist() == [True, False, False, False]


def test_first_event_horizon_and_bootstrap_gradient():
    flags = torch.zeros(32, 5, dtype=torch.bool)
    flags[0, 0] = True
    flags[2, 0] = True
    flags[25, 1] = True
    flags[26, 2] = True
    flags[31, 3] = True
    cut = cutoff(flags, 5)
    assert cut.tolist() == [6, 31, 32, 32, 32]
    r = torch.ones(32, 5, requires_grad=True)
    v = torch.zeros(33, 5, requires_grad=True)
    alive = torch.ones_like(r)
    result, labels = flat_returns(r, alive, v, flags, event_delay=5)
    full, target = flat_returns(r, alive, v)
    assert torch.equal(labels, target)
    assert torch.equal(result[2:], full[2:])
    dr, dv = torch.autograd.grad(result.sum(), (r, v))
    assert torch.equal((dr != 0).sum(0), cut)
    assert torch.equal((dv != 0).int().argmax(0), cut)
    z = {
        "old_stop": cut.numpy(),
        "old": np.stack([flags.T.numpy(), np.zeros((5, 32), bool)], axis=-1),
        "old_return": result.detach().numpy(),
        "reward": r.detach().T.numpy(),
        "values": v.detach().T.numpy(),
        "alive": alive.T.numpy(),
    }
    verify(z, "old")
    z["old_stop"][0] += 1
    with pytest.raises(AssertionError):
        verify(z, "old")


def test_gradient_delta_preserves_shared_loss_terms():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    old = x.square()
    new = x * 3
    shared = x.sin().sum()
    base = shared - old.mean()
    direct = shared - new.mean()

    def grad(y):
        return torch.autograd.grad(y, x, retain_graph=True)[0]

    torch.testing.assert_close(grad(base) + grad((old - new).mean()), grad(direct))


def test_seed_consistency_uses_paired_snapshots_and_separate_mean():
    from scripts.online.tri_shadow_step import consistency

    pairs = []
    for seed in range(2):
        for t in range(20):
            x = torch.tensor([1.0 + t, 1.0 + seed])
            pairs.append(torch.stack([x, x + torch.tensor([0.5, 0.0])]))
    table = consistency({"probe": pairs})
    assert len(table) == 21
    np.testing.assert_allclose(table.relative_to_between, 0.5)
    np.testing.assert_allclose(table.change_cosine, 1.0)
    assert table.iloc[-1].stop == "mean_vector"


def test_gain_and_loss_require_same_foot():
    import pandas as pd

    from scripts.online.tri_shadow_report import paired

    df = pd.DataFrame(
        {
            "seed": [0, 0, 0, 0],
            "clean": True,
            "stand": False,
            "physical": [6, 6, 6, -1],
            "old": [7, 6, 6, -1],
            "new": [10, 7, 6, 10],
            "change": [2, 0, 0, -9],
            "gain": [1.0, 0.0, 0.0, -2.0],
        }
    )
    rows = paired(df)
    assert [r["n"] for r in rows[:4]] == [1, 1, 1, 1]
    assert [r["changed"] for r in rows[:4]] == [1, 0, 0, 1]
