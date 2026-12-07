"""Offline-only next-touchdown supervision for one complete G1 recording."""

import numpy as np

from research_a.perception.frames import heading
from research_a.perception.odometry import contact_switches
from research_a.robots.g1 import CONTROL_DECIMATION as D


def touchdowns(load, *, swing=40, span=10, gap=10):
    """500 Hz ticks. Bridge up to gap inactive samples as in walking_audit."""
    events = []
    for active in contact_switches(load).T:
        hits = np.flatnonzero(active)
        starts = []
        for run in np.split(hits, np.flatnonzero(np.diff(hits) > gap + 1) + 1):
            if not len(run):
                continue
            i = run[0]
            if i >= swing and not active[i - swing : i].any() and run[-1] - i >= span:
                starts.append(i)
        events.append(np.asarray(starts, dtype=int))
    return events


def labels(load, pose, feet, *, terminated, **thresholds):
    """One row per complete transition. Missing xy is zero-filled, always masked."""
    n = len(load)
    for a, shape in ((load, (n, 2)), (pose, (n, 7)), (feet, (n, 2, 3))):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Expected finite array of shape {shape}")
    if n <= D:
        raise ValueError("No full control interval")
    tick = np.arange((n - 1) // D) * D
    basis = np.stack([heading(p)[1] for p in pose[tick]])
    if not np.isfinite(basis).all():
        raise ValueError("Undefined pelvis heading")
    nxt = np.full((len(tick), 2), -1, dtype=int)
    xy = np.zeros((*nxt.shape, 2))
    events = touchdowns(load, **thresholds)
    for k, hits in enumerate(events):
        idx = hits.searchsorted(tick, side="right")
        ok = idx < len(hits)
        nxt[ok, k] = hits[idx[ok]]
        delta = feet[nxt[ok, k], k, :2] - pose[tick[ok], :2]
        xy[ok, k] = np.einsum("nij,nj->ni", basis[ok], delta)
    missing = nxt < 0
    outside = ((xy < [-0.68, -0.68]) | (xy > [1.48, 0.68])).any(axis=-1)
    return {
        "tick": tick,
        "left": events[0],
        "right": events[1],
        "next_tick": nxt,
        "xy": xy,
        "no_event": missing,
        "terminated": missing & terminated,
        "truncated": missing & (not terminated),
        "out_of_domain": outside,
        "valid": ~(missing | outside),
    }
