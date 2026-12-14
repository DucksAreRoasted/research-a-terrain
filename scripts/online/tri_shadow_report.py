"""P8: distinguish changed actor horizons from paired physical event agreement."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_forced_report import valid_prefix
from scripts.online.tri_forced_validate import encode, summary
from scripts.online.tri_phase_report import fit, prepare, select
from scripts.online.tri_phase_transfer import stratified


def gradients(a, delta):
    a = a.astype(float)
    delta = delta.astype(float)
    b = a + delta
    n = np.linalg.norm
    return {
        "old_norm": n(a),
        "new_norm": n(b),
        "delta_norm": n(delta),
        "relative": n(delta) / n(a),
        "cosine": a @ b / (n(a) * n(b)),
    }


def verify(z, arm):
    cut = z[arm + "_stop"]
    onset = encode(z[arm])
    expected = np.where(onset < 0, 32, np.minimum(32, onset // 2 + 6))
    np.testing.assert_array_equal(cut, expected)
    values = z["values"]
    reward = z["reward"]
    alive = z["alive"]
    g = values[:, -1]
    for t in reversed(range(32)):
        g = reward[:, t] + 0.99 * alive[:, t] * np.where(
            t + 1 == cut, values[:, t + 1], g
        )
    np.testing.assert_allclose(g, z[arm + "_return"], rtol=2e-6, atol=2e-6)


def evaluate(folder, seed, train, target):
    path = folder / f"{seed}.npz"
    m, x, _, _ = prepare(path)
    score = fit(train, target, x["all"], 109)
    with np.load(path) as d:
        for k in d.files:
            arr = d[k]
            if arr.dtype.kind == "f" and not np.isfinite(arr).all():
                raise ValueError(f"Invalid physical trace in {k}")
        t = m.tick.to_numpy()[:, None] + np.arange(32)
        w = m.world.to_numpy()[:, None]
        valid = valid_prefix(
            d["episode"][t, w], d["fallen"][t, w], d["impulse_velocity"][t, w].any(-1)
        )
        truth = (
            (~d["contact"][t, w].astype(bool))
            & d["next_contact"][t, w].astype(bool)
            & (d["missing"][t, w] > 0.3)
        )
    m["clean"] = valid.all(1)
    records = []
    logs = []
    for stop, g in m.groupby("stop"):
        with np.load(folder / f"shadow_{stop}.npz") as f:
            z = dict(f)
        np.testing.assert_array_equal(z["tick"], g.tick)
        np.testing.assert_array_equal(z["world"], g.world)
        records.append(dict(seed=seed, stop=stop, **gradients(z["grad"], z["delta"])))
        for arm in ["old", "new"]:
            verify(z, arm)
        full = z["values"][:, -1]
        for j in reversed(range(32)):
            full = z["reward"][:, j] + 0.99 * z["alive"][:, j] * full
        z["full_return"] = full
        for arm in ["old", "new"]:
            mask = z[arm + "_stop"] == 32
            np.testing.assert_allclose(
                full[mask], z[arm + "_return"][mask], atol=2e-6, rtol=2e-6
            )
        logs.append(z)
    a, b = (np.stack([z[k] for z in logs]) for k in ("grad", "delta"))
    records.append(
        dict(seed=seed, stop="mean_vector", **gradients(a.mean(0), b.mean(0)))
    )
    for k in (
        "stand",
        "full_return",
        "old_stop",
        "new_stop",
        "old_return",
        "new_return",
    ):
        m[k] = np.concatenate([z[k] for z in logs])
    events = {"physical": truth}
    for arm in ("old", "new"):
        events[arm] = np.concatenate([z[arm] for z in logs])
        m[arm + "_any"] = events[arm].any((1, 2))
    # Only the first 26 steps can shorten the 32-reward horizon.
    for k, v in events.items():
        m[k] = encode(v[:, :26] & valid[:, 5:31, None])
    m["change"] = m.new_stop - m.old_stop
    m["gain"] = m.new_return - m.old_return
    m["seed"] = seed
    picks = {
        "uniform": select(m, np.zeros(len(m)), 512),
        "target": select(m, score, 512),
        "balanced": stratified(m, score, 512),
    }
    for k, ids in picks.items():
        m[k] = m.index.isin(ids)
    return m, records


def metrics(m):
    groups = {
        "all": m,
        "moving_full": m[m.clean & ~m.stand],
        **{k: m[m[k]] for k in ("uniform", "target", "balanced")},
    }
    rows = []
    for name, g in groups.items():
        for family, d in [("all", g), *g.groupby("family")]:
            for arm in ["old", "new"]:
                cut = d[arm + "_stop"]
                rows.append(
                    dict(
                        seed=d.seed.iloc[0],
                        selection=name,
                        family=family,
                        any_event=d[arm + "_any"].sum(),
                        shortened=(cut < 32).sum(),
                        skipped=(32 - cut).sum(),
                        **summary(d, arm),
                    )
                )
    return rows


def changes(m):
    groups = {
        "all": m,
        "moving_full": m[m.clean & ~m.stand],
        **{k: m[m[k]] for k in ("uniform", "target", "balanced")},
    }
    rows = []
    for k, g in groups.items():
        d = g[g.change != 0]
        rows.append(
            {
                "seed": g.seed.iloc[0],
                "selection": k,
                "n": len(g),
                "changed": len(d),
                "earlier": (d.change < 0).sum(),
                "later": (d.change > 0).sum(),
                "mean_steps": d.change.mean(),
                "mean_delta": d.gain.mean(),
                "mean_abs": d.gain.abs().mean(),
                "positive": (d.gain > 0).sum(),
                "overall": g.gain.mean(),
            }
        )
    return rows


def paired(m):
    rows = []
    for name, g in [("all", m), ("moving_full", m[m.clean & ~m.stand])]:

        def hit(x, reference=g.physical):
            return (
                (x >= 0)
                & (reference >= 0)
                & (x % 2 == reference % 2)
                & ((x // 2 - reference // 2).abs() <= 2)
            )

        a = hit(g.old)
        b = hit(g.new)
        for label, mask in [
            ("gained", b & ~a),
            ("lost", a & ~b),
            ("both", a & b),
            ("neither", ~a & ~b),
        ]:
            h = g[mask]
            d = h[h.change != 0]
            rows.append(
                {
                    "seed": g.seed.iloc[0],
                    "selection": name,
                    "agreement": label,
                    "n": len(h),
                    "changed": len(d),
                    "earlier": (d.change < 0).sum(),
                    "later": (d.change > 0).sum(),
                    "sum_delta": d.gain.sum(),
                    "abs_delta": d.gain.abs().sum(),
                    "positive": (d.gain > 0).sum(),
                    "skipped_delta": -d.change.sum(),
                }
            )
    return rows


def run(root, p6, out, seeds):
    out.mkdir(parents=True, exist_ok=True)
    _, train, labels, _ = prepare(p6 / "707.npz")
    grad = []
    rows = []
    effects = []
    agreement = []
    for seed in seeds:
        m, r = evaluate(
            root / str(seed), seed, train["all"], labels[32].risk_complete.to_numpy()
        )
        m.to_csv(
            out / f"windows_{seed}.csv.gz",
            index=False,
            float_format="%.9g",
            compression={"method": "gzip", "mtime": 0},
        )
        grad += r
        rows += metrics(m)
        effects += changes(m)
        agreement += paired(m)
    for name, items in [
        ("events", rows),
        ("gradients", grad),
        ("changes", effects),
        ("agreement", agreement),
    ]:
        pd.DataFrame(items).to_csv(
            out / f"{name}.csv", index=False, float_format="%.10g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("p6", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[1212, 1313])
    args = p.parse_args()
    run(args.root, args.p6, args.out, args.seeds)
