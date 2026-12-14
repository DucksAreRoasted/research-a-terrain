"""P12 aggregate signed-pair perturbations without treating directions as independent routes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_pulse_collect import CASES, CORE, EXTRA
from scripts.online.tri_value_phase import realized


def compare(x, keep, ref, arm, milli, seed):
    n = len(keep)

    def stack(a):
        return a.reshape(32, 6, n, *a.shape[2:])[:, :, keep]

    target = stack(x["target"]).astype(float)
    feet = stack(x["feet"]).astype(float)
    delta = target - target[:, :1]
    np.testing.assert_allclose(
        abs(delta[0, 1:3]), abs(delta[0, 3:5]), rtol=0, atol=2e-7
    )
    sq = (delta**2).mean(-1)
    distance = np.linalg.norm(feet - feet[:, :1], axis=-1).mean(-1) * 1000
    reward = stack(realized(x["reward"], x["failed"])).sum(0)
    cells = stack(x["cell"])
    records = []
    for name, s in [
        ("input", slice(1, 3)),
        ("direct", slice(3, 5)),
        ("sham", slice(5, 6)),
    ]:
        a = ref[["row", "kind", "tick", "trial"]].copy()
        a["milli"] = milli
        a["seed"] = seed
        a["arm"] = arm
        a["type"] = name
        energy = sq[:, s].mean(1)
        contact = cells[:, s]
        a["ever_cell"] = contact.any((0, 1))
        a["first_cell"] = np.where(a.ever_cell, contact.any(1).argmax(0) + 1, 33)
        a["failed"] = stack(x["failed"])[:, s].any((0, 1))
        a["mm32"] = distance[-1, s].mean(0)
        a["gain_abs"] = abs(reward[s] - reward[0]).mean(0)
        a["gain"] = (reward[s] - reward[0]).mean(0)
        a["energy"] = energy[1:].mean(0)
        a["late"] = energy[-8:].mean(0)
        a["peak"] = energy.max(0)
        if name != "sham":
            z = delta[0, s]
            refz = delta[0, 1:3]
            a["cosine"] = (
                (z * refz).sum(-1)
                / (np.linalg.norm(z, axis=-1) * np.linalg.norm(refz, axis=-1)).clip(
                    min=1e-20
                )
            ).mean(0)
        a[[f"e{i}" for i in range(1, 33)]] = energy.T
        records.append(a)
    return pd.concat(records, ignore_index=True)


def onset(x, y, keep, ref):
    def select(z):
        a = z["target"].reshape(32, 6, len(keep), 29).astype(float)
        return (a[:, 1:5] - a[:, :1])[:, :, keep].reshape(32, -1, 29)

    a, b = select(x), select(y)
    cell = x["cell"].reshape(32, 6, len(keep))[:, 1:5, keep].reshape(32, -1)
    t = np.where(cell.any(0), cell.argmax(0), 32)
    pre = np.arange(32)[:, None] < t
    d = pd.concat([ref[["row", "kind"]]] * 4, ignore_index=True)
    d["type"] = np.repeat(["input", "direct"], 2 * keep.sum())
    d["step"] = t + 1
    d["pre_max"] = np.where(pre, abs(a - b).max(-1), 0).max(0)
    for name, z in [("normal", a), ("locked", b)]:
        e = (z * z).mean(-1)
        d[name] = e[1:].sum(0)
        d[name + "_post"] = np.where(pre, 0, e).sum(0)
        d[name + "_at"] = np.where(np.arange(32)[:, None] == t, e, 0).sum(0)
    return d


def onset_summary(d):
    for (milli, seed, source), g in d.groupby(["milli", "seed", "type"]):
        for group, m in groups(g):
            f = m[m.step <= 32]
            yield {
                "milli": milli,
                "seed": seed,
                "type": source,
                "group": group,
                "n": len(m),
                "events": len(f),
                "median_step": f.step.median(),
                "pre_max": m.pre_max.max(),
                "post_share": m.normal_post.sum() / m.normal.sum()
                if m.normal.sum()
                else np.nan,
                "at_normal": np.sqrt(f.normal_at.mean()),
                "at_locked": np.sqrt(f.locked_at.mean()),
                "at_lower": (f.normal_at > f.locked_at).mean(),
                "post_reduction": 1 - m.locked_post.sum() / m.normal_post.sum()
                if m.normal_post.sum()
                else np.nan,
            }


def read(root, out, levels):
    events = []
    rows = []
    for level in levels:
        ref = pd.read_csv(root / "branches" / f"row{level}.csv")
        with np.load(root / "branches" / f"row{level}_150.npz") as f:
            keep = f["keep"]
            np.testing.assert_array_equal(f["ticks"][keep], ref.tick)
            np.testing.assert_array_equal(f["lanes"][keep] // 6, ref.trial)
        for milli, seed in CASES:
            for arm in CORE + (EXTRA if (milli, seed) == CASES[0] else ()):
                with np.load(out / f"{level}_{milli}_{seed}_{arm}.npz") as f:
                    x = dict(f)
                if arm == "normal":
                    initial = x["target"][0]
                    base = x
                if arm == "fixed_cells":
                    events.append(
                        onset(base, x, keep, ref).assign(milli=milli, seed=seed)
                    )
                np.testing.assert_allclose(x["target"][0], initial, rtol=0, atol=2e-6)
                rows.append(compare(x, keep, ref, arm, milli, seed))
    d = pd.concat(rows, ignore_index=True)
    if not (d[d.type != "sham"].e1 > 0).all():
        raise ValueError("Cannot normalize a missing impulse")
    return d, pd.DataFrame(onset_summary(pd.concat(events, ignore_index=True)))


def groups(d):
    yield "all", d
    if (d.row >= 7).any():
        yield "hard", d[d.row >= 7]
    yield from d.groupby("kind")


def summarize(d):
    results = []
    for (milli, seed, arm, source), g in d.groupby(["milli", "seed", "arm", "type"]):
        for group, m in groups(g):
            ratios = np.sqrt(m.e32 / m.e1) if source != "sham" else None
            row = {
                "milli": milli,
                "seed": seed,
                "arm": arm,
                "type": source,
                "group": group,
                "n": len(m),
                "ever_cell": m.ever_cell.mean(),
                "failed": m.failed.sum(),
                "mm32": m.mm32.mean(),
                "gain_abs": m.gain_abs.mean(),
                "gain": m.gain.mean(),
                "rms_after": np.sqrt(m.energy.mean()),
                "late_rms": np.sqrt(m.late.mean()),
                "cosine": m.cosine.mean(),
            }
            if ratios is not None:
                row.update(
                    aggregate_ratio=np.sqrt(m.e32.mean() / m.e1.mean()),
                    median_ratio=ratios.median(),
                    q90=ratios.quantile(0.9),
                    grow=(ratios > 1).mean(),
                    late_grow=(m.late > m.e1).mean(),
                    peak_share=m.e32.nlargest(max(len(m) // 20, 1)).sum() / m.e32.sum(),
                )
            row.update({f"rms{i}": np.sqrt(m[f"e{i}"].mean()) for i in range(1, 33)})
            results.append(row)
    return pd.DataFrame(results)


def sensitivity(d):
    rows = []
    for (milli, seed, source), g in d[d.type != "sham"].groupby(
        ["milli", "seed", "type"]
    ):
        for group, m in groups(g):
            keys = ["row", "kind", "trial", "tick"]
            arms = {arm: y.set_index(keys).sort_index() for arm, y in m.groupby("arm")}
            for field in ("energy", "late", "e32", "gain_abs", "mm32"):
                a = arms["normal"][field]
                for arm, frame in arms.items():
                    b = frame[field]
                    if not b.index.equals(a.index):
                        raise ValueError("Unpaired windows")
                    delta = a - b
                    route = delta.groupby(level=[0, 1, 2]).mean()
                    drop = (delta.sum() - delta.groupby(level=[0, 1]).sum()) / (
                        a.sum() - a.groupby(level=[0, 1]).sum()
                    )
                    rows.append(
                        {
                            "milli": milli,
                            "seed": seed,
                            "type": source,
                            "group": group,
                            "metric": field,
                            "arm": arm,
                            "reduction": delta.sum() / a.sum(),
                            "positive": (delta > 0).mean(),
                            "routes": len(route),
                            "better_routes": (route > 0).sum(),
                            "drop_min": drop.min(),
                            "drop_max": drop.max(),
                        }
                    )
    return pd.DataFrame(rows)


def run(root, folder, out, levels):
    out.mkdir(parents=True, exist_ok=True)
    d, events = read(root, folder, levels)
    events.to_csv(out / "onset.csv", index=False, float_format="%.10g")
    d.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    summarize(d).to_csv(out / "summary.csv", index=False, float_format="%.10g")
    sensitivity(d).to_csv(out / "paired.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    args = p.parse_args()
    run(args.root, args.folder, args.out, args.rows)
