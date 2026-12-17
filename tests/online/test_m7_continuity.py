import numpy as np

from scripts.online.m7_events import continuity, events


def sample():
    d = {
        "foot": np.zeros((100, 2, 3)),
        "sole": np.ones((100, 2)),
        "load": np.zeros((100, 2)),
        "bad": np.zeros(100, bool),
        "cmd": np.zeros((100, 3)),
        "vel": np.zeros((100, 3)),
    }
    for k in range(4):
        d["load"][10 + 20 * k : 24 + 20 * k, k % 2] = 200
    return d


def test_repeated_substep_contacts_and_slide():
    d = sample()
    d["load"][16, 0] = 0
    assert len(events(d)) == 4
    d["foot"][10:21, 0, 0] = np.arange(11) * 0.01
    assert not events(d)[0][-1]
    d["sole"][30:41, 1] = 0.5
    assert not events(d)[1][-1]


def test_turn_reverse_and_command_interruption():
    d = sample()
    d["cmd"][:, 2] = 0.6
    d["vel"][:, 2] = 0.5
    assert continuity(events(d), 0, d, 3) == (3, "ok")
    d["vel"][35:55, 2] = 0
    assert continuity(events(d), 0, d, 3) == (1, "stall")
    assert continuity(events(d), 0, d, 3, tracking=None) == (3, "ok")
    d["cmd"][:] = [-0.3, 0, 0]
    d["vel"][:] = [-0.2, 0, 0]
    assert continuity(events(d), 0, d, 3) == (3, "ok")


def test_censoring_and_failure():
    d = sample()
    assert continuity(events(d), 0, d) == (3, "censored")
    d["bad"][-1] = True
    assert continuity(events(d), 0, d) == (3, "terminal")
    d["load"][30:44, 1] = 0
    assert continuity(events(d), 0, d)[0] == 0
