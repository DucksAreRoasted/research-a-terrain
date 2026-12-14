from collections import deque

import torch

from scripts.online.tri_courses import MODES, intervene


def test_delay_and_height_without_coordinate_leakage():
    buf = deque(maxlen=16)
    nominal = torch.tensor([[0.0, 0.11], [0.0, -0.11]])
    perm = torch.rand(2, 49)
    for tick in range(19):
        data = torch.full((len(MODES), 3, 2, 51), tick / 20.0)
        data[..., 2] = 2
        data[..., 3] = 0
        data[:, 1, 1, 2:] = 2
        original = data.clone()
        out = intervene(data.flatten(2), nominal, perm, buf).view_as(data)
        assert torch.equal(original, data)

        def get(mode, out=out):
            return out[MODES.index(mode)]

        for mode in ("normal", "repeat", "nominal"):
            assert torch.equal(get(mode), data[MODES.index(mode)])
        for lag in (5, 15):
            assert torch.all(get(f"lag{lag}")[..., 0] == max(0, tick - lag) / 20.0)
        assert torch.equal(get("height15")[..., 2:], get("lag15")[..., 2:])
        assert torch.equal(get("height15")[..., :2], get("normal")[..., :2])
        assert torch.equal(get("coord")[..., 2:], get("normal")[..., 2:])
        assert (get("coord")[..., :2] == nominal).all()
        assert torch.equal(get("mean") == 2, get("normal") == 2)
        assert (get("fill")[1, 1, 2:] == 0).all()
        torch.testing.assert_close(
            get("mean")[0, 0, 3], torch.tensor(tick / 20.0 * 47 / 48)
        )
        torch.testing.assert_close(get("fill")[0, 0, 2], get("mean")[0, 0, 3])
        assert torch.equal(get("fill")[0, 0, 3:], get("normal")[0, 0, 3:])


def test_rerendered_scan_partition():
    from scripts.online.tri_scan import split_scans

    a = torch.zeros(2, 102)
    b = a.clone()
    a[:, 2:4] = 2.0
    b[:, 2:5] = torch.tensor([2.0, 0.12, 0.2])
    b[:, 5] = 2.0
    old, switches, common, new = split_scans(a, b)
    assert torch.equal(old, a)
    assert torch.equal(new, b)
    assert torch.equal(switches[0, 2:6], torch.tensor([2.0, 0.12, 0.0, 2.0]))
    assert torch.equal(common[0, 2:6], torch.tensor([2.0, 2.0, 0.2, 0.0]))


def test_paired_summary_counts_reversals_and_rejects_missing_arm(tmp_path):
    import json

    import pytest

    pd = pytest.importorskip("pandas")

    from scripts.online.tri_summary import KINDS, courses

    meta = {"rows": [1], "repeats": 1, "modes": ["normal", "flat"]}
    (tmp_path / "protocol.json").write_text(json.dumps(meta))
    records = [
        {
            "row": 1,
            "kind": kind,
            "trial": 0,
            "mode": mode,
            "passed": int(i != j),
            "fell": int(i == j),
            "exited": 0,
            "far_m": 5,
            "mae_mps": 0.1,
            "valid_frac": 0.7,
        }
        for i, kind in enumerate(KINDS)
        for j, mode in enumerate(meta["modes"])
    ]
    path = tmp_path / "row1.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    table, _ = courses(tmp_path)
    assert table.loc["flat", ["lost", "gained", "passed"]].tolist() == [1, 1, 5]
    pd.DataFrame(records[:-1]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        courses(tmp_path)
