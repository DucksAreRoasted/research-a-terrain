"""Locate the original P1 gain error relative to baseline contact without rescoring candidates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def realized(reward, failed):
    alive = np.ones_like(failed)
    alive[1:] = ~np.logical_or.accumulate(failed[:-1], axis=0)
    return reward * alive * 0.99 ** np.arange(len(reward))[:, None]


def onset(contact, failed, lag):
    n = len(contact)
    flag = contact.copy()
    for j in range(1, lag + 1):
        flag[j:] &= ~contact[:-j]
    flag[:lag] = False
    live = np.ones_like(failed)
    live[1:] = ~np.logical_or.accumulate(failed[:-1], axis=0)
    return np.where(flag.any(-1) & live, np.arange(n)[:, None], n).min(0)


def parts(error, start):
    step = np.arange(error.shape[0])[:, None]
    delta = step - start
    return {
        "before": (delta < 0) & (start < len(error)),
        "impact": delta == 0,
        "next5": (delta > 0) & (delta <= 5),
        "later": delta > 5,
        "none": np.broadcast_to(start == len(error), error.shape),
    }


def run(root, out):
    rows = []
    errors = []
    for level in [1, 3, 5, 7, 9]:
        with np.load(root / f"row{level}_150.npz") as f:
            z = dict(f)
        n = len(z["keep"])
        base = np.arange(n)
        a = realized(z["wm_reward"], z["wm_failed"])
        b = realized(z["reward"], z["failed"])
        choice = a.sum(0).reshape(6, n)[:-1].argmax(0)
        picked = base + n * choice
        model = a[:, picked] - a[:, base]
        physical = b[:, picked] - b[:, base]
        error = model - physical
        keep = z["keep"]
        m = pd.read_csv(root / f"row{level}.csv")
        for k, v in [
            ("tick", z["ticks"]),
            ("trial", z["lanes"] // 6),
            ("choice", choice),
            ("model", model.sum(0)),
            ("physics", physical.sum(0)),
            ("bias", error.sum(0)),
        ]:
            np.testing.assert_allclose(m[k], v[keep], atol=1e-7)
        m = m[
            ["row", "kind", "trial", "tick", "choice", "model", "physics", "bias"]
        ].copy()
        for name, idx, key, lag in [
            ("base", base, "loaded", 1),
            ("winner", picked, "loaded", 1),
            ("air3", base, "loaded", 3),
            ("force", base, "contact", 1),
        ]:
            m[name] = onset(z[key][:, idx], z["failed"][:, idx], lag)[keep]
        rows.append(m)
        errors.append(error[:, keep])
    df = pd.concat(rows, ignore_index=True)
    err = np.concatenate(errors, 1)
    assert len(df) == 576
    table = []
    for name in ["base", "winner", "air3", "force"]:
        masks = parts(err, df[name].to_numpy())
        assert np.all(sum(masks.values()) == 1)
        for k, mask in masks.items():
            df[name + "_" + k] = (mask * err).sum(0)
        for label, g in [("all", df), ("hard", df[df.row >= 7]), *df.groupby("kind")]:
            ids = g.index
            for phase, mask in masks.items():
                v = err[:, ids] * mask[:, ids]
                count = mask[:, ids].sum()
                table.append(
                    {
                        "anchor": name,
                        "group": label,
                        "n": len(ids),
                        "phase": phase,
                        "windows": mask[:, ids].any(0).sum(),
                        "steps": count,
                        "net": v.sum() / len(ids),
                        "abs": abs(v).sum() / len(ids),
                        "per_step": v.sum() / max(count, 1),
                        "abs_per_step": abs(v).sum() / max(count, 1),
                    }
                )
    df.to_csv(out / "routes.csv", index=False, float_format="%.10g")
    pd.DataFrame(table).to_csv(out / "phases.csv", index=False, float_format="%.10g")
    # Swap landing times within level, kind and fork tick. This retains the time profile of each group.
    rng = np.random.default_rng(941)
    null = []
    for anchor in ["base", "air3"]:
        at = df[anchor].to_numpy()
        groups = [g.index.to_numpy() for _, g in df.groupby(["row", "kind", "tick"])]
        perm = np.broadcast_to(at, (1000, len(at))).copy()
        for ids in groups:
            perm[:, ids] = rng.permuted(perm[:, ids], axis=1)
        for label, ids in [("all", df.index), ("hard", df[df.row >= 7].index)]:
            for measure, x in [("signed", err), ("absolute", abs(err))]:
                cum = np.vstack([np.zeros(len(at)), x.cumsum(0)])
                for phase, l, r in [
                    ("impact", 0, 1),
                    ("next5", 1, 6),
                    ("first6", 0, 6),
                ]:

                    def value(t, ids=ids, cum=cum, l=l, r=r):
                        return (
                            cum[(t[..., ids] + r).clip(max=32), ids]
                            - cum[(t[..., ids] + l).clip(max=32), ids]
                        ).mean(-1)

                    observed = value(at)
                    draws = value(perm)
                    null.append(
                        {
                            "anchor": anchor,
                            "group": label,
                            "measure": measure,
                            "phase": phase,
                            "observed": observed,
                            "shuffle_mean": draws.mean(),
                            "p025": np.quantile(draws, 0.025),
                            "p975": np.quantile(draws, 0.975),
                        }
                    )
    pd.DataFrame(null).to_csv(out / "shuffle.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
