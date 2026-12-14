"""P25: independently vary reward horizon and forecast-only slip penalty."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_slip_room import KEY, SCORES, matrix, pick, prepare

HORIZONS = (32, 48, 64)
ID = KEY + ["pulse"]


def risk(trace, contact, failed):
    """First two consecutive top contacts, followed by four complete ticks after onset."""
    near, speed = trace[..., 0], trace[..., 1]
    live = ~np.logical_or.accumulate(failed, axis=0)
    mask = (near > 0) & (contact >= 0.5) & live[..., None]
    both = mask[:-1] & mask[1:]
    first = np.where(both.any(0), both.argmax(0), len(trace))
    t = first.min(1)
    side = first.argmin(1)
    idx = np.arange(len(t))
    k = np.minimum(t[None, :] + np.arange(1, 5)[:, None], len(trace) - 1)
    valid = (t + 4 < len(trace)) & live[k[-1], idx]
    value = (speed * contact * near)[k, idx, side].sum(0) * 20
    return np.where(valid, value, np.nan)


def extract(root, branches):
    for (split, cm), g in branches.groupby(["split", "cm"]):
        out = g[ID].copy()
        with np.load(root / f"{split}_{cm}.npz") as z:
            n = z["wm_reward"].shape[1] // 6
            ids = (g.pulse * n + g.trial * 6 + g.tile).to_numpy()
            for key in SCORES:
                reward, failed, trace, contact = [
                    z[key + "_" + k] for k in ["reward", "failed", "trace", "contact"]
                ]
                if reward.shape != (64, 6 * n) or not all(
                    np.isfinite(x).all() for x in [reward, failed, trace, contact]
                ):
                    raise ValueError("Incomplete prediction")
                for h in HORIZONS:
                    r = returns(reward[:h], failed[:h])
                    gain = r - np.tile(r[:n], 6)
                    if h == 32:
                        np.testing.assert_allclose(gain[ids], g[key], atol=2e-5, rtol=0)
                    out[f"score{h}_{key}"] = gain[ids]
                    out[f"risk{h}_{key}"] = risk(trace[:h], contact[:h], failed[:h])[
                        ids
                    ]
        yield out


def array(d, field, h):
    return np.stack([matrix(d, f"{field}{h}_{k}") for k in SCORES], axis=-1)


def penalty(r):
    # Require at least two complete forecasts for every candidate, otherwise abstain.
    n = np.isfinite(r).sum(-1)
    valid = (n >= 2).all(1)
    avg = np.nansum(r, axis=-1) / np.maximum(n, 1)
    return np.where(valid[:, None], avg, 0), valid


def decide(pred):
    for h in HORIZONS:
        score = array(pred, "score", h).mean(-1)
        if not np.isfinite(score).all():
            raise ValueError("Missing returns")
        yield f"r{h}", score.argmax(1), np.ones(len(score), bool)
        for k in sorted({h, 64}):
            p, valid = penalty(array(pred, "risk", k))
            for w in [0.001, 0.005, 0.01]:
                yield f"r{h}_p{k}_{w}", (score - w * p).argmax(1), valid


def evaluate(pred, physical):
    rules = list(decide(pred))
    base = rules[0][1]
    for run, raw in physical.groupby("run"):
        d = prepare(raw)
        pd.testing.assert_frame_equal(pred[ID], d[ID])
        np.testing.assert_array_equal(
            base, d[SCORES].mean(axis=1).to_numpy().reshape(-1, 6)[:, :5].argmax(1)
        )
        start = d.iloc[::6][KEY].reset_index(drop=True)
        for name, ids, valid in rules:
            z = start.copy()
            z["active"] = valid
            z["changed"] = base != ids
            for field in [
                "gain32",
                "gain192",
                "passed192",
                "post_mm",
                "post10",
                "post40",
                "load_ms",
                "side",
                "overhang",
                "hit",
            ]:
                v = matrix(d, field).astype(float)
                z[field] = pick(v, ids)
                z["d_" + field] = pick(v, ids) - pick(v, base)
            for terrain, g in [("boxes", z[z.tile >= 2]), ("stairs", z[z.tile < 2])]:
                for label, s in [("all", g), *g.groupby("split")]:
                    by = s.groupby(["split", "tile"]).d_post_mm.mean()
                    yield dict(
                        run=run,
                        terrain=terrain,
                        group=label,
                        rule=name,
                        n=len(s),
                        active=s.active.sum(),
                        changed=s.changed.sum(),
                        passed=s.passed192.sum(),
                        gained=(s.d_passed192 > 0).sum(),
                        lost=(s.d_passed192 < 0).sum(),
                        pairs=s.d_post_mm.count(),
                        same_foot_delta=s.loc[s.d_side == 0, "d_post_mm"].mean(),
                        different_pairs=s.loc[s.d_side != 0, "d_post_mm"].count(),
                        different_delta=s.loc[s.d_side != 0, "d_post_mm"].mean(),
                        different_sum=s.loc[s.d_side != 0, "d_post_mm"].sum(),
                        templates_better=(by < 0).sum(),
                        **{
                            k: s[k].mean()
                            for k in [
                                "gain32",
                                "gain192",
                                "post_mm",
                                "d_post_mm",
                                "d_post10",
                                "d_post40",
                                "d_load_ms",
                                "d_hit",
                                "d_overhang",
                            ]
                        },
                    )


def accuracy(pred, physical):
    i, j = np.triu_indices(5, 1)
    for run, raw in physical.groupby("run"):
        d = prepare(raw)
        pd.testing.assert_frame_equal(pred[ID], d[ID])
        stair = d.tile.to_numpy()[::6] < 2
        slip = matrix(d, "post_mm")
        side = matrix(d, "side")
        real = slip[:, i] - slip[:, j]
        for h in HORIZONS:
            cost, active = penalty(array(pred, "risk", h))
            delta = cost[:, i] - cost[:, j]
            for name, terrain in [("stairs", stair), ("boxes", ~stair)]:
                split = d.split.to_numpy()[::6]
                for label, mask in [
                    ("all", terrain),
                    ("A", terrain & (split == "A")),
                    ("B", terrain & (split == "B")),
                    ("common", terrain & penalty(array(pred, "risk", 32))[1]),
                ]:
                    ok = (
                        mask[:, None]
                        & active[:, None]
                        & (side[:, i] == side[:, j])
                        & (np.abs(real) >= 1)
                    )
                    product = (real * delta)[ok]
                    yield {
                        "run": run,
                        "terrain": name,
                        "group": label,
                        "h": h,
                        "windows": (mask & active).sum(),
                        "pairs": len(product),
                        "correct": (product > 0).sum(),
                        "ties": (product == 0).sum(),
                        "accuracy": ((product > 0).sum() + 0.5 * (product == 0).sum())
                        / (len(product) or np.nan),
                    }


def run(root, source, out):
    out.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(source, float_precision="round_trip")
    if root.is_dir():
        pred = (
            pd.concat(extract(root, prepare(d[d.run == "first"])))
            .sort_values(ID)
            .reset_index(drop=True)
        )
        pred.to_csv(
            out / "predictions.csv.gz",
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    else:
        pred = pd.read_csv(root, float_precision="round_trip")
    pd.DataFrame(accuracy(pred, d)).to_csv(
        out / "accuracy.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(evaluate(pred, d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "source", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
