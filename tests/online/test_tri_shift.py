import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_shift_report import reliable, switches


def test_switch_excludes_sham_and_keeps_old_score_on_new_geometry():
    w0 = np.array([[0, 1, 0, 0, 0, 4.0]])
    p0 = np.array([[0, 2, 1, 0, 0, 0.0]])
    w = np.array([[0, 1, 2, 0, 0, 5.0]])
    p = np.array([[0, 3, 1, 0, 4, 0.0]])
    d = switches(w0, p0, w, p)
    assert d.old.item() == 1 and d.new.item() == 2
    assert d.pred_delta.item() == 1 and d.real_delta.item() == -2
    assert d.need.item() == 1 and d.oracle.item() == 4
    assert not d.exact.item()
    np.testing.assert_allclose(d.response, [1.25])
    with pytest.raises(ValueError):
        switches(w0, p0, w, p[:, :5])


def test_stable_rejects_noisy_and_original_mistakes():
    a = np.tile([0, 1, 0, 0, 0, 0.0], (3, 1))
    b = np.tile([0, 0, 1, 0, 0, 0.0], (3, 1))
    p0 = a.copy()
    p0[1] = b[1]
    first = switches(a, p0, b, b).assign(
        split="dev", tile=0, trial=range(3), cm=1, run="first"
    )
    second = first.assign(run="repeat")
    second.loc[2, "sham0"] = 0.1
    s = list(reliable(pd.concat([first, second])))
    row = next(r for r in s if r["group"] == "required")
    assert row["n"] == row["changed"] == row["both_better"] == 1
