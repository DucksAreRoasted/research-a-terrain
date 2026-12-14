"""First top landing, slip and survival on the P5 mirrored box matrix."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_support import LAYOUTS, SHA, SHIFTS, change, parameters

KEY = ["anchor", "trial"]
HIDDEN = ["narrow", "wide", "shift_left", "shift_right"]
VISIBLE = ["center", "left_in", "left_out", "right_in", "right_out"]


def landing(load, slip, failed, margin, outside, upright, threshold=20):
    # Group a 2 ms trace by world. Require six consecutive ms on the same foot.
    ticks, n, sub, feet = load.shape
    if sub != 10 or feet != 2 or slip.shape != load.shape:
        raise ValueError("Expected two 500 Hz foot traces")
    for x in (load, slip, margin, outside, upright):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite inputs")

    def flatten(x):
        return x.transpose(0, 2, 1, 3).reshape(ticks * sub, n, feet)

    alive = np.repeat(~np.logical_or.accumulate(failed, axis=0), sub, axis=0)
    force = flatten(load)
    mask = (force >= threshold) & alive[..., None]
    sustained = mask[:-2] & mask[1:-1] & mask[2:]
    first = np.where(sustained.any(0), sustained.argmax(0), ticks * sub)
    idx = np.arange(n)
    t = first.min(1)
    hit = t < ticks * sub
    tie = hit & (first[:, 0] == first[:, 1])
    step = np.minimum(t, ticks * sub - 1)
    side = np.where(tie, force[step, idx].argmax(1), first.argmin(1))
    sample = step // sub
    window = t[None, :] + np.arange(50)[:, None]
    valid = (
        hit
        & (window[-1] < ticks * sub)
        & alive[np.minimum(window[-1], ticks * sub - 1), idx]
    )
    k = window.clip(max=ticks * sub - 1)
    on = mask[k, idx, side]
    increments = np.where(on, flatten(slip)[k, idx, side], 0).astype(np.float64) * 2
    distance = increments.sum(0)
    # Evaluate body recovery at the end of the first 0.4 s.
    late = sample + 20
    recovery = (
        hit
        & (late < ticks)
        & ~np.logical_or.accumulate(failed, axis=0)[late.clip(max=ticks - 1), idx]
    )
    return pd.DataFrame(
        {
            "hit": hit,
            "tie": tie,
            "first_ms": np.where(hit, 2 * t, np.nan),
            "side": np.where(hit, side, -1),
            "margin_mm": np.where(hit, 1000 * margin[sample, idx, side], np.nan),
            "overhang": np.where(hit, outside[sample, idx, side], np.nan),
            "load_ms": np.where(valid, on.sum(0) * 2, np.nan),
            "impact_mm": np.where(valid, increments[:10].sum(0), np.nan),
            "post_mm": np.where(valid, increments[10:].sum(0), np.nan),
            "slip_mm": np.where(valid, distance, np.nan),
            "tilt_deg": np.where(
                recovery,
                np.degrees(
                    np.arccos(upright[late.clip(max=ticks - 1), idx].clip(-1, 1))
                ),
                np.nan,
            ),
        }
    )


def read(folder, meta, edit):
    np.testing.assert_allclose(
        meta["geometries"][edit], parameters(LAYOUTS, change(*SHIFTS[edit]))
    )
    with np.load(folder / f"{edit}.npz") as z:
        failed = z["failed"]
        args = [
            z[k] for k in ("load", "slip", "failed", "margin", "outside", "upright")
        ]
        df = landing(*args)
        for threshold in [10, 40]:
            df[f"slip{threshold}"] = landing(*args, threshold=threshold).slip_mm
        n = len(df) // 6
        row = np.arange(len(df))
        df["anchor"] = row % 6
        df["trial"] = (row % n) // 6
        df["pulse"] = row // n
        df["edit"] = edit
        df["survived"] = ~failed.any(0)
        df["passed"] = df.survived & (
            z["x"][-1] >= np.asarray(LAYOUTS)[row % 6, 0] + 0.5
        )
        for k, v in [
            ("wm", returns(z["wm_reward"], z["wm_failed"])),
            ("physics", returns(z["reward"][:32], failed[:32])),
            ("long", returns(z["reward"], failed)),
        ]:
            df[k] = v - np.tile(v[:n], 6)
        for horizon in (16, 48, 64):
            v = returns(z["reward"][:horizon], failed[:horizon])
            df[f"r{horizon}"] = v - np.tile(v[:n], 6)
        np.testing.assert_allclose(df.wm.to_numpy()[-n:], 0, atol=2e-5)
        return df


def choose(d):
    # Decisions on nominal and single-boundary edits only. Simulated labels excluded.
    bank = d[d.edit.isin(VISIBLE) & (d.pulse < 5)].pivot(
        index=KEY + ["pulse"], columns="edit", values="wm"
    )[VISIBLE]
    if not np.isfinite(bank.to_numpy()).all():
        raise ValueError("Incomplete scenario set")
    mean = bank.mean(axis=1)
    decisions = []
    for rule, score in [
        ("base", bank.center),
        ("mean", mean),
        ("lcb", mean - 0.5 * bank.std(axis=1, ddof=0)),
        ("worst", bank.min(axis=1)),
    ]:
        w = score.unstack("pulse").iloc[:, 1:]
        rank = (
            w.max(axis=1).groupby(level="anchor").rank(ascending=False, method="first")
        )
        count = rank.groupby(level="anchor").transform("size")
        actions = w.idxmax(axis=1).where(rank <= count // 2, 0)
        decisions.append(actions.rename("pulse").reset_index().assign(rule=rule))
    for rule, pulse in [("noop", 0), ("sham", 5)]:
        decisions.append(decisions[0].assign(rule=rule, pulse=pulse))
    return pd.concat(decisions, ignore_index=True)


def summarize(d, cols):
    return d.groupby(cols).agg(
        n=("hit", "size"),
        acted=("acted", "sum"),
        gain=("physics", "mean"),
        harm=("harm", "sum"),
        long_gain=("long", "mean"),
        hit=("hit", "sum"),
        late=("late", "sum"),
        margin=("margin_mm", "median"),
        outside=("overhang", "mean"),
        loaded=("load_ms", "mean"),
        slip=("slip_mm", "mean"),
        impact=("impact_mm", "mean"),
        post=("post_mm", "mean"),
        p90=("slip_mm", lambda x: x.quantile(0.9)),
        slip10=("slip10", "mean"),
        slip40=("slip40", "mean"),
        tilt=("tilt_deg", "mean"),
        survived=("survived", "sum"),
        passed=("passed", "sum"),
    )


def main(folder, out):
    meta = json.loads((folder / "protocol.json").read_text())
    if meta["sha256"] != SHA or not np.load(folder / "prefix.npz")["keep"].all():
        raise ValueError("Unexpected cohort")
    d = pd.concat([read(folder, meta, k) for k in SHIFTS], ignore_index=True)
    d["harm"] = d.physics < -0.005
    d["acted"] = d.pulse.between(1, 4)
    d["late"] = d.hit & d.slip_mm.isna()
    d["domain"] = np.where(
        d.edit.isin(HIDDEN),
        "combined",
        np.where(d.edit == "center", "center", "single"),
    )
    picks = choose(d[KEY + ["wm", "pulse", "edit"]])
    matched = picks.merge(d, on=KEY + ["pulse"])
    if len(matched) != len(picks) * len(SHIFTS):
        raise ValueError("Incomplete matches")
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    d.to_csv(out / "branches.csv", index=False, float_format="%.9f")
    picks.to_csv(out / "choices.csv", index=False)
    for name, cols in [
        ("summary", ["domain", "rule"]),
        ("layouts", ["edit", "rule"]),
        ("anchors", ["domain", "anchor", "rule"]),
    ]:
        table = summarize(matched, cols)
        table.to_csv(out / f"{name}.csv", float_format="%.9f")
        if name == "summary":
            print(table.round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.folder, args.out)
