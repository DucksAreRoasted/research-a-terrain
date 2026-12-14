"""Decompose critic and trajectory residuals on paired archived physical continuations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_forced_validate import encode


def tail(x, cut, alive):
    # cut is the number of completed rewards. V_cut is already in x[cut-1].
    n, h = x.shape[:2]
    cut = np.broadcast_to(cut, (n,))
    if np.any((cut < 1) | (cut > h)):
        raise ValueError("Invalid cutoff")
    keep = np.arange(h) >= cut[:, None]
    factors = np.where(keep, 0.99 * alive.astype(float), 1.0)
    discount = np.cumprod(factors, 1)
    weights = np.column_stack([np.ones(n), discount[:, :-1]]) * keep
    reward = (weights * x[:, :, 0]).sum(1)
    end = discount[:, -1] * x[:, -1, 1]
    value = x[np.arange(n), cut - 1, 1]
    return value, reward, end, weights


def total(x, cut, alive):
    cut = np.broadcast_to(cut, (len(x),))
    discount = np.cumprod(0.99 * alive.astype(float), 1)
    weights = np.column_stack([np.ones(len(x)), discount[:, :-1]])
    value = x[np.arange(len(x)), cut - 1, 1]
    return (weights * x[:, :, 0] * (np.arange(x.shape[1]) < cut[:, None])).sum(
        1
    ) + discount[np.arange(len(x)), cut - 1] * value


def load(root, label, d):
    points = np.load(root / f"{label}.npy")
    for i in range(0, len(points), 2048):
        p = points[i : i + 2048]
        t, e = p[:, :2].T
        x = np.load(root / f"{label}_{i // 2048}.npy")
        assert len(x) == len(p) and np.isfinite(x).all()
        ix = t[:, None] + np.arange(x.shape[1])
        w = e[:, None]
        np.testing.assert_array_equal(x[:, :, 0, 3:5], d["next_contact"][ix, w])
        np.testing.assert_array_equal(x[:, :, 0, 5:7] > 0.3, d["missing"][ix, w] > 0.3)
        np.testing.assert_allclose(x[..., 7:].sum(-1), x[..., 0], rtol=1e-5, atol=2e-6)
        df = pd.DataFrame(
            {
                "tick": t + int(d["first"]),
                "world": e,
                "tile": d["tile"][t, e],
                "family": d["families"][d["tile"][t, e]],
                "step": d["step"][t, e],
                "explore": d["explore"][t, e],
                "version": d["policy_version"][t, e],
            }
        )
        if label == "event":
            df[["foot", "pair", "risk"]] = p[:, 2:]
        yield df, x, ix, w


def uniform(root, d):
    frames = []
    for m, x, ix, w in load(root, "uniform", d):
        ok = (
            ~d["push"][ix, w][:, 1:].any(1)
            & ~d["fallen"][ix, w].any(1)
            & ~d["timeout"][ix, w].any(1)
        )
        m["clean"] = ok
        r, l, f = x.transpose(2, 0, 1, 3)
        p = f[:, :, 3:5]
        b = np.concatenate(
            [d["contact"][ix[:, :1], w].astype(np.float32), p[:, :-1]], 1
        )
        h = f[:, :, 5:7]
        arms = {
            "physical": ~d["contact"][ix, w]
            & d["next_contact"][ix, w]
            & (r[:, :, 5:7] > 0.3),
            "old": (1 - b) * p * h > 0.3,
            "new": (b < 0.5) & (p >= 0.5) & (h > 0.3),
        }
        for arm, event in arms.items():
            m[arm] = encode(event[:, :26])
        m["full"] = total(r, 32, np.ones_like(r[:, :, 2]))
        m["full_soft"] = total(r, 32, r[:, :, 2])
        m["full_logged"] = total(l, 32, np.ones_like(l[:, :, 2]))
        m["full_wm"] = total(f, 32, f[:, :, 2])
        for arm in ("old", "new", "physical"):
            a = m[arm].to_numpy()
            cut = np.where(a < 0, 32, a // 2 + 6)
            m[arm + "_total"] = total(f, cut, f[:, :, 2])
            m[arm + "_real"] = total(r, cut, np.ones_like(r[:, :, 2]))
        a = m.new.to_numpy()
        cut = np.where(a < 0, 32, a // 2 + 6)
        m["remaining"] = 32 - cut
        for name, y, s in [
            ("actual", r, np.ones_like(r[:, :, 2])),
            ("logged", l, np.ones_like(l[:, :, 2])),
            ("soft", r, r[:, :, 2]),
            ("model", f, f[:, :, 2]),
        ]:
            v, reward, end, _ = tail(y, cut, s)
            m[name + "_v"] = v
            m[name + "_tail"] = reward + end
            m[name + "_gap"] = v - reward - end
        m["shift"] = m.model_v - m.actual_v
        m["prediction"] = m.model_v - m.actual_tail
        np.testing.assert_allclose(m.prediction, m["shift"] + m.actual_gap, atol=1e-6)
        m["changed"] = np.where(m.old < 0, 32, m.old // 2 + 6) != cut
        m["match"] = (
            (m.physical >= 0)
            & (a >= 0)
            & (a % 2 == m.physical % 2)
            & (abs(a // 2 - m.physical // 2) <= 2)
        )
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def event_rows(root, d):
    rows = []
    for m, x, ix, w in load(root, "event", d):
        for t in (10, 16, 32, 70):
            fall = d["fallen"][ix, w][:, :t]
            ended = np.logical_or.accumulate(fall, 1)
            prior = np.column_stack([np.zeros(len(m), bool), ended[:, :-1]])
            push = d["push"][ix, w][:, :t].copy()
            push[:, 0] = False
            invalid = ((push | d["timeout"][ix, w][:, :t]) & ~prior).any(1)
            for kind, slot, soft in [
                ("actual", 0, False),
                ("logged", 1, False),
                ("soft", 0, True),
            ]:
                y = x[:, :t, slot]
                s = ~fall
                if soft:
                    s = s * y[:, :, 2]
                v, r, end, weights = tail(y, 6, s)
                a = m.copy()
                a["mode"] = kind
                a["future"] = t - 6
                a["valid"] = ~invalid & ~ended[:, 5]
                a["fell"] = ended[:, -1]
                a["value"] = v
                a["rewards"] = r
                a["end"] = end
                a["gap"] = v - r - end
                for j, k in enumerate(d["terms"]):
                    a[k] = (weights * y[:, :, 7 + j]).sum(1)
                np.testing.assert_allclose(a[d["terms"]].sum(axis=1), r, atol=1e-5)
                rows.append(a)
    return pd.concat(rows, ignore_index=True)


def save(df, path):
    df.to_csv(
        path,
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None,
    )


def diagnostics(m, field):
    y = m[field]
    group = m.groupby("tile")[field].agg(["sum", "size"])
    other = (y.sum() - group["sum"]) / (len(m) - group["size"]).replace(0, np.nan)
    return {
        "n": len(m),
        "worlds": m.world.nunique(),
        "tiles": len(group),
        "mean": y.mean(),
        "median": y.median(),
        "mae": y.abs().mean(),
        "positive": (y > 0).mean(),
        "world_balanced": m.groupby("world")[field].mean().mean(),
        "tile_balanced": m.groupby("tile")[field].mean().mean(),
        "drop_min": other.min(),
        "drop_max": other.max(),
    }


def groups(m):
    yield "all", m
    yield from m.groupby("family")


def summarize(out, u, e, terms):
    rows = []
    for (mode, future), g in e[e.valid].groupby(["mode", "future"]):
        risk = g[g.risk == 1].set_index("pair")
        ctrl = g[g.risk == 0].set_index("pair")
        ids = risk.index.intersection(ctrl.index)
        case = risk.loc[ids]
        ref = ctrl.loc[ids]
        assert (case.tile == ref.tile).all() and (case.foot == ref.foot).all()
        diff = case.copy()
        fields = ["value", "rewards", "end", "gap", *terms]
        diff[fields] = case[fields] - ref[fields]
        np.testing.assert_allclose(
            diff.gap, diff.value - diff.rewards - diff.end, atol=2e-6
        )
        for category, frame in [
            ("risk", risk),
            ("paired", case),
            ("control", ref),
            ("difference", diff),
            ("fall", risk[risk.fell]),
            ("intact", risk[~risk.fell]),
            ("first_per_world", risk.sort_values("tick").drop_duplicates("world")),
        ]:
            if frame.empty:
                continue
            for family, m in groups(frame):
                rows.append(
                    {
                        "mode": mode,
                        "future": future,
                        "group": category,
                        "family": family,
                        **diagnostics(m, "gap"),
                        **m[fields].mean().to_dict(),
                    }
                )
    save(pd.DataFrame(rows), out / "events.csv")
    rows = []
    z = u[u.clean].copy()
    z["new_error"] = z.new_total - z.full
    z["old_error"] = z.old_total - z.full
    z["mae_change"] = z.new_error.abs() - z.old_error.abs()
    z["soft_change"] = (z.new_total - z.full_soft).abs() - (
        z.old_total - z.full_soft
    ).abs()
    z["logged_change"] = (z.new_total - z.full_logged).abs() - (
        z.old_total - z.full_logged
    ).abs()
    z["time"] = z.tick + z.new // 2
    z["foot"] = z.new % 2
    c = z[z.changed]
    for cat, frame in [
        ("all", z),
        ("new", z[z.new >= 0]),
        ("changed", c),
        ("matched", c[c.match]),
        ("unmatched", c[~c.match]),
        ("added", c[c.old < 0]),
        (
            "dedup",
            c.assign(distance=(c.new // 2 - 15).abs())
            .sort_values(["distance", "tick"])
            .drop_duplicates(["world", "time", "foot"]),
        ),
        ("non_explore", c[~c.explore]),
    ]:
        for family, m in groups(frame):
            rows.append(
                {
                    "group": cat,
                    "family": family,
                    **diagnostics(m, "mae_change"),
                    "old_mae": m.old_error.abs().mean(),
                    "new_mae": m.new_error.abs().mean(),
                    "full_mae": (m.full_wm - m.full).abs().mean(),
                    "old_bias": m.old_error.mean(),
                    "new_bias": m.new_error.mean(),
                    **m[
                        [
                            "actual_gap",
                            "logged_gap",
                            "soft_gap",
                            "model_gap",
                            "shift",
                            "prediction",
                            "soft_change",
                            "logged_change",
                            "remaining",
                        ]
                    ]
                    .mean()
                    .to_dict(),
                }
            )
    save(pd.DataFrame(rows), out / "windows.csv")


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(root / "archive.npz") as f:
        d = dict(f)
    u = uniform(root, d)
    e = event_rows(root, d)
    summarize(out, u, e, d["terms"])
    save(u[u.clean], out / "windows.csv.gz")
    save(e, out / "landings.csv.gz")
    print(
        "clean",
        u.clean.sum(),
        len(u),
        "landings",
        e.query('risk==1 and future==26 and mode=="actual"').shape,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
