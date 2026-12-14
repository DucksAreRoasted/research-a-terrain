import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_live_report import MODES, audit, compare
from scripts.online.tri_route_live import choose


def fixture():
    state = np.zeros((6, 71))
    state[:, 36] = np.arange(6)
    mode = (np.arange(30) // 6 + 1) % 5
    d = pd.DataFrame(
        {
            "lane": np.arange(30),
            "kind": np.tile(list("abcdef"), 5),
            "row": 1,
            "trial": 0,
            "mode": np.array(MODES)[mode],
            "passed": 1,
            "fell": 0,
            "exited": 0,
            "steps": 300,
            "mm": 10.0,
            "ms": 50.0,
            "edge": 2.0,
        }
    )
    lanes = np.flatnonzero(np.isin(mode, [1, 2, 3]))
    bank = np.zeros((4, 5, len(lanes)))
    bank[0, 1] = 2
    bank[2, 2] = 1
    bank[1, 4] = bank[3, 4] = 1.5
    return d, {
        "state0": np.tile(state, (5, 1)),
        "mode": mode,
        "bank150": bank,
        "lanes150": lanes,
        "ids150": choose(bank, mode[lanes]),
    }


def test_only_live_planners_and_distinct_origin_rules():
    d, z = fixture()
    np.testing.assert_array_equal(z["ids150"], np.repeat([1, 2, 4], 6))
    a = audit(d, z, 1, 1)
    assert a.calls.sum() == 18 and a.actions.sum() == 18
    z["ids150"][0] = 0
    with pytest.raises(AssertionError):
        audit(d, z, 1, 1)


def test_audit_rejects_mismatched_initial_state_and_after_episode_action():
    d, z = fixture()
    z["state0"][10, 0] = 1
    with pytest.raises(AssertionError):
        audit(d, z, 1, 1)
    d, z = fixture()
    d.loc[0, "steps"] = 150
    with pytest.raises(AssertionError):
        audit(d, z, 1, 1)


def test_paired_denominators():
    d, z = fixture()
    d.loc[0, ["fell", "passed", "mm"]] = [1, 0, 100]
    row = next(compare(audit(d, z, 1, 1)))
    assert row["ref"] == "raw" and row["policy"] == "x4"
    assert row["net"] == 1 and row["both_pass"] == 5 and row["mm_delta"] == 0


def test_disagreement_separates_scoring_from_different_states():
    from scripts.online.tri_live_report import decisions, disagreements

    d, z = fixture()
    g = next(decisions(d, z))
    row = next(disagreements(g))
    assert row["different_execution"] == 6 and row["different_rule_on_ref"] == 6
    assert row["different_state_ref_rule"] == 0
    g.loc[g["mode"] == "x4", "raw"] = 4
    row = next(disagreements(g))
    assert row["different_state_ref_rule"] == 6
    assert row["different_rule_on_policy"] == 0
