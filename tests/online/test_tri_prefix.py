import numpy as np
import pytest

pytest.importorskip("pandas")
from scripts.online.tri_prefix_collect import controls, schedules
from scripts.online.tri_prefix_report import attribution, paired


def test_schedule_boundaries_and_missing_touch():
    table = {name: mask for name, mask, _ in schedules(np.array([0, 10, 31, 32]))}
    np.testing.assert_array_equal(table["mix1"].sum(0), [1, 11, 32, 32])
    np.testing.assert_array_equal(table["mix2"].sum(0), [5, 5, 0, 0])
    np.testing.assert_array_equal(table["mix3"], table["live_five"])
    np.testing.assert_array_equal(table["mix1"], table["live_hit"])
    assert (table["mix1"].astype(int) + table["mix2"] + table["mix4"] == 1).all()
    for k in (8, 16, 24):
        np.testing.assert_array_equal(table[f"prefix{k}"], ~table[f"suffix{k}"])


def test_matched_duration_permutation_excludes_self_when_possible():
    first = np.arange(10) + 1
    d = {
        "keep": np.ones(10, bool),
        "lanes": np.zeros(10, int),
        "ticks": np.repeat([150, 300, 450, 600], [1, 2, 3, 4]),
        "wm_contact": np.zeros((32, 10, 2)),
        "wm_failed": np.zeros((32, 10), bool),
    }
    runs = list(controls(first, d))
    counts = np.stack([r[1].sum(0) for r in runs[:3]])
    for t in np.unique(d["ticks"]):
        ids = np.flatnonzero(d["ticks"] == t)
        for r in counts:
            np.testing.assert_array_equal(np.sort(r[ids]), first[ids] + 6)
        for j in ids:
            if len(ids) > 1:
                np.testing.assert_array_equal(
                    np.sort(counts[: len(ids) - 1, j]), first[ids[ids != j]] + 6
                )
    assert runs[-1][1].all()


def test_symmetric_interaction_and_paired_contrasts():
    # An interaction shared by two phases is split equally, the third is inert.
    values = [np.array([3 - float(k & 3 == 3)]) for k in range(8)]
    np.testing.assert_allclose(np.stack(attribution(values)).ravel(), [0.5, 0.5, 0])
    trace = np.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(
        paired(trace, [0, 1], [0, 3]), np.tile([0, 2], (3, 1))
    )
