"""P29. Audit every recorded action against causal scores, then pair full episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["row", "kind", "trial"]
MODES = ["none", "raw", "p20", "x4", "sham"]
TICKS = [150, 300, 450, 600, 750]


def audit(d, z, row, repeats):
    n = 6 * repeats
    if len(d) != 5 * n or not d.row.eq(row).all() or d.kind.nunique() != 6:
        raise ValueError("Incomplete course")
    np.testing.assert_array_equal(d.lane, np.arange(len(d)))
    np.testing.assert_array_equal(d.trial, d.lane % n // 6)
    np.testing.assert_array_equal(d.kind, np.tile(d.kind[:6], 5 * repeats))
    mode = z["mode"]
    np.testing.assert_array_equal(mode, (d.lane // n + d.trial + row) % 5)
    np.testing.assert_array_equal(d["mode"], np.asarray(MODES)[mode])
    state = z["state0"]
    np.testing.assert_array_equal(state, np.tile(state[:n], (5, 1)))
    if state.shape != (5 * n, 71) or len(np.unique(state[:n, 36:38], axis=0)) != n:
        raise ValueError("Missing distinct initial velocities")
    if not np.isfinite(d.select_dtypes("number")).all().all() or (d.ms <= 0).any():
        raise ValueError("Invalid measurements")
    end = d.passed + d.fell + d.exited
    if (
        (end > 1).any()
        or ((end == 0) & (d.steps != 1050)).any()
        or not d.steps.between(1, 1050).all()
    ):
        raise ValueError("Inconsistent termination")
    d = d.copy()
    d["timeout"] = 1 - end
    d["speed"] = d.mm / d.ms
    d["edge_rate"] = d.edge / (d.steps * 0.02)
    d["calls"] = 0
    d["actions"] = 0
    for tick in TICKS:
        expected = np.flatnonzero(
            np.isin(mode, [1, 2, 3]) & (d.steps.to_numpy() > tick)
        )
        if not len(expected) and f"lanes{tick}" not in z:
            continue
        lanes = z[f"lanes{tick}"]
        np.testing.assert_array_equal(lanes, expected)
        bank = z[f"bank{tick}"]
        if bank.shape != (4, 5, len(lanes)) or not np.isfinite(bank).all():
            raise ValueError("Invalid forecast")
        np.testing.assert_array_equal(bank[:, 0], 0)
        ids = z[f"ids{tick}"]
        for j, origin in [(1, bank[0]), (2, bank[2]), (3, bank.mean(0))]:
            use = mode[lanes] == j
            np.testing.assert_array_equal(ids[use], origin[:, use].argmax(0))
        d.loc[lanes, "calls"] += 1
        d.loc[lanes, "actions"] += (ids != 0).astype(int)
    return d


def summarize(d):
    for label, g in [
        ("all", d),
        ("high", d[d.row >= 7]),
        *d.groupby("kind"),
        *d.groupby("row"),
    ]:
        for mode, x in g.groupby("mode"):
            row = {"group": label, "mode": mode, "n": len(x)}
            for k in ["passed", "fell", "exited", "timeout", "calls", "actions"]:
                row[k] = x[k].sum()
            for k in ["steps", "speed", "edge_rate", "ms", "mm"]:
                row[k] = x[k].mean()
            yield row


def compare(d):
    if d.duplicated(KEY + ["mode"]).any() or not d.groupby(KEY).size().eq(5).all():
        raise ValueError("Missing or duplicated arm")
    arms = {k: x.set_index(KEY).sort_index() for k, x in d.groupby("mode")}
    for ref, policy in [
        ("raw", "x4"),
        ("p20", "x4"),
        ("none", "x4"),
        ("none", "raw"),
        ("none", "p20"),
        ("raw", "p20"),
        ("none", "sham"),
    ]:
        x, y = arms[ref], arms[policy]
        pd.testing.assert_index_equal(x.index, y.index)
        delta = y.passed - x.passed
        both = (x.passed == 1) & (y.passed == 1)
        for label, g in [
            ("all", x),
            ("high", x[x.index.get_level_values("row") >= 7]),
            *x.groupby(level="kind"),
            *x.groupby(level="row"),
        ]:
            if g.empty:
                continue
            idx = g.index
            z = delta.loc[idx]
            ok = idx[both.loc[idx]]
            totals = z.groupby(level=["row", "kind"]).sum()
            row = {
                "group": label,
                "ref": ref,
                "policy": policy,
                "n": len(z),
                "gained": (z > 0).sum(),
                "lost": (z < 0).sum(),
                "net": z.sum(),
                "layouts_up": (totals > 0).sum(),
                "layouts_down": (totals < 0).sum(),
                "both_pass": len(ok),
                "drop_net_min": z.sum() - totals.max(),
                "drop_net_max": z.sum() - totals.min(),
            }
            for k in ["steps", "speed", "edge_rate", "mm", "ms"]:
                v = y.loc[ok, k] - x.loc[ok, k]
                row[k + "_delta"] = v.mean()
                row[k + "_lower"] = (v < 0).sum()
                row[k + "_median"] = v.median()
            yield row


def decisions(d, z):
    for tick in TICKS:
        if f"lanes{tick}" not in z:
            continue
        lanes = z[f"lanes{tick}"]
        bank = z[f"bank{tick}"]
        g = d.iloc[lanes][KEY + ["mode"]].copy()
        g["tick"] = tick
        g["executed"] = z[f"ids{tick}"]
        for name, s in [("raw", bank[0]), ("p20", bank[2]), ("x4", bank.mean(0))]:
            g[name] = s.argmax(0)
        yield g


def disagreements(d):
    # Report rule changes on both states. They can cancel rather than add.
    for a, b in [("raw", "x4"), ("p20", "x4"), ("raw", "p20")]:
        one = d[d["mode"] == a]
        two = d[d["mode"] == b]
        match = one.merge(two, on=KEY + ["tick"], suffixes=("_a", "_b"), validate="1:1")
        for label, x in [
            ("all", match),
            *match.groupby("tick"),
            *match.groupby("kind"),
        ]:
            yield {
                "group": label,
                "ref": a,
                "policy": b,
                "n": len(x),
                "different_execution": (x.executed_a != x.executed_b).sum(),
                "different_rule_on_ref": (x[a + "_a"] != x[b + "_a"]).sum(),
                "different_rule_on_policy": (x[a + "_b"] != x[b + "_b"]).sum(),
                "different_state_ref_rule": (x[a + "_a"] != x[a + "_b"]).sum(),
                "different_state_policy_rule": (x[b + "_a"] != x[b + "_b"]).sum(),
            }


def run(source, out):
    meta = json.loads((source / "protocol.json").read_text())
    if meta["modes"] != MODES or meta["ticks"] != TICKS:
        raise ValueError("Unexpected protocol")
    chunks = []
    events = []
    for row in [1, 3, 5, 7, 9]:
        with np.load(source / f"row{row}.npz") as z:
            chunks.append(
                audit(pd.read_csv(source / f"row{row}.csv"), z, row, meta["repeats"])
            )
            events.extend(decisions(chunks[-1], z))
    calls = pd.concat(events, ignore_index=True)
    d = pd.concat(chunks, ignore_index=True)
    out.mkdir(exist_ok=True, parents=True)
    for name, df in [
        ("episodes", d),
        ("decisions", calls),
        ("disagreements", pd.DataFrame(disagreements(calls))),
        ("summary", pd.DataFrame(summarize(d))),
        ("paired", pd.DataFrame(compare(d))),
    ]:
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
