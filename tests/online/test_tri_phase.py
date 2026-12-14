import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from scripts.online.tri_phase_report import events, features, outcomes, select


def fixture():
    episode = np.zeros((100, 2), int)
    step = np.broadcast_to(np.arange(100)[:, None], episode.shape)
    contact = np.zeros((*episode.shape, 2), bool)
    return {
        "episode": episode,
        "step": step,
        "fallen": np.zeros_like(episode, bool),
        "contact": contact,
        "next_contact": contact.copy(),
        "missing": np.ones_like(contact, float),
        "load": np.full((100, 2, 10, 2), 35.0),
        "impulse_velocity": np.zeros((100, 2, 6)),
    }


def test_complete_risk_window_and_reset_boundary():
    d = fixture()
    d["next_contact"][26, 0, 0] = True
    d["next_contact"][27, 1, 1] = True
    ev = events(d)

    def labels():
        return outcomes(d, np.zeros(2, int), np.arange(2), 32, ev)

    assert labels().risk_complete.tolist() == [True, False]
    d["episode"][30:, 0] = 1
    assert not labels().risk_complete.any()
    d["episode"][:] = 0
    d["fallen"][31, 0] = True
    assert not labels().risk_complete.any()


def test_risky_transition_requires_air_load_and_uneven_height():
    d = fixture()
    d["next_contact"][[2, 5, 9, 14, 20], 0, 0] = True
    d["contact"][4, 0, 0] = True
    d["load"][9, 0, :, 0] = 0
    d["missing"][14, 0, 0] = 0.1
    event = events(d)
    assert np.flatnonzero(event["risk"][:, 0]).tolist() == [20]
    assert np.flatnonzero(event["landing"][:, 0]).tolist() == [14, 20]


def test_start_features_cannot_use_future_or_previous_episode():
    d = fixture()
    scan = np.zeros((100, 2, 102))
    step = d["step"].copy()
    step[10, 0] = 1

    def read():
        return features(d["contact"], step, scan, np.array([10]), np.array([0]))["all"]

    before = read()
    d["contact"][:9] = True
    d["contact"][11:] = True
    scan[11:] = 2
    np.testing.assert_array_equal(before, read())


def test_phase_budget_per_snapshot():
    m = pd.DataFrame(
        {"stop": [50] * 3 + [100] * 3, "world": [0, 0, 1] * 2, "tick": [1, 2, 1] * 2}
    )
    scores = np.array([4, 3, 2] * 2)
    assert select(m, scores, 2).tolist() == [0, 1, 3, 4]
    assert select(m, scores, 2, True).tolist() == [0, 2, 3, 5]


def test_balanced_keeps_per_snapshot_terrain_counts():
    from scripts.online.tri_phase_transfer import stratified

    d = pd.DataFrame(
        {
            "stop": [50] * 6 + [100] * 6,
            "world": list(range(6)) * 2,
            "tick": list(range(12)),
            "family": list("aabbabbabaab"),
        }
    )
    ids = stratified(d, np.arange(12), 3)
    keep = d.iloc[ids].groupby(["stop", "family"]).size()
    original = d.groupby("stop").head(3).groupby(["stop", "family"]).size()
    pd.testing.assert_series_equal(keep, original)
