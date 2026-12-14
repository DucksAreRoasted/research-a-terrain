"""Audit within-leg signed contrasts for fixed D8500 selections and paired physical outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_selection import candidates, read
from scripts.online.tri_value_phase import realized


def contrasts(values, choice):
    if values.shape != (len(choice), 4) or not np.isin(choice, [1, 2, 3, 4]).all():
        raise ValueError("Only active four-way choices are valid")
    i = np.arange(len(choice))
    k = choice - 1
    return values[i, k] - values[i, k ^ 1]


def collect(root, folder, row):
    branch = folder / "branches"
    ref = read(branch, row)
    active = ref.choice > 0
    d = ref.loc[active, ["row", "kind", "trial", "tick", "choice"]].copy()
    choice = d.choice.to_numpy()
    d["selected"] = ref.loc[active, "full_p_selected"]
    values = candidates(ref[active], "full", "p")
    d["reverse"] = d.selected - contrasts(values, choice)
    d["other"] = values.reshape(-1, 2, 2).max(2)[
        np.arange(len(d)), 1 - (choice - 1) // 2
    ]
    with np.load(branch / f"row{row}_150.npz") as f:
        z = dict(f)
    with np.load(root / f"row{row}.npz") as f:
        extra = dict(f)
    terms = [k[5:] for k in z if k.startswith("real_")]
    fields = {}
    for name in ["p", "w", "forced"]:
        x = extra if name != "p" else z
        prefix = name + "_" if name != "p" else "real_"
        failed = x["failed" if name == "p" else prefix + "failed"]
        r = x["reward" if name == "p" else prefix + "reward"]
        np.testing.assert_allclose(sum(x[prefix + k] for k in terms), r, atol=1e-6)
        for term in ["total", *terms]:
            a = realized(r if term == "total" else x[prefix + term], failed)
            a = a.reshape(32, 6, -1)[:, 1:5, z["keep"]][:, :, active.to_numpy()]
            for phase, part in [("full", a), ("after", a[12:])]:
                y = contrasts(part.sum(0).T, choice)
                if term == "total" and name != "forced":
                    np.testing.assert_allclose(
                        y, 2 * ref.loc[active, f"{phase}_{name}_direction"], atol=2e-6
                    )
                fields[f"{phase}_{name}_{term}"] = y
    return pd.concat([d, pd.DataFrame(fields, index=d.index)], axis=1)


def loss_class(d, threshold=0.005):
    return np.select(
        [
            d.selected >= -threshold,
            d.reverse > threshold,
            d.other > threshold,
            np.maximum(d.reverse, d.other) >= -threshold,
        ],
        ["not_loss", "reverse", "other", "near"],
        "all_loss",
    )


def summarize(d):
    terms = [k.removeprefix("full_w_") for k in d if k.startswith("full_w_")]
    for split, g in d.groupby("split"):
        for group, x in [("all", g), *g.groupby("kind")]:
            for band, m in [
                ("all", x),
                ("wrong", x[x.full_p_total < 0]),
                ("right", x[x.full_p_total >= 0]),
            ]:
                if not len(m):
                    continue
                for phase in ["after", "full"]:
                    for term in terms:
                        w, p, f = (
                            m[f"{phase}_{s}_{term}"] for s in ["w", "p", "forced"]
                        )
                        yield {
                            "split": split,
                            "group": group,
                            "band": band,
                            "phase": phase,
                            "term": term,
                            "n": len(m),
                            "model": w.mean(),
                            "physics": p.mean(),
                            "forced": f.mean(),
                            "bias": (w - p).mean(),
                            "weighted": (w - p).sum() / len(x),
                            "mae": abs(w - p).mean(),
                            "forced_mae": abs(f - p).mean(),
                            "forced_bias": (f - p).mean(),
                            "delta": (w - f).mean(),
                            "negative": (p < -0.005).sum(),
                            "positive": (p > 0.005).sum(),
                            "forced_negative": (f < 0).sum(),
                        }


def losses(d):
    for split, g in d.groupby("split"):
        for group, x in [("all", g), *g.groupby("kind")]:
            for tol in [0, 0.005, 0.01]:
                c = loss_class(x, tol)
                yield {
                    "split": split,
                    "group": group,
                    "threshold": tol,
                    "n": len(x),
                    "loss": (c != "not_loss").sum(),
                    "oracle_skip_gain": (-x.selected[c != "not_loss"]).sum() / len(x),
                    "oracle_reverse_gain": (x.reverse - x.selected)
                    .clip(lower=0)
                    .mean(),
                    "same_leg_improves": (
                        (c != "not_loss") & (x.reverse > x.selected)
                    ).sum(),
                    **{
                        k: (c == k).sum()
                        for k in ["reverse", "other", "near", "all_loss"]
                    },
                }


def run(root, cache, out):
    out.mkdir(exist_ok=True, parents=True)
    d = pd.concat(
        [
            collect(cache, root / sub, row).assign(split=split)
            for split, sub, levels in [
                ("P1", "", [1, 3, 5, 7, 9]),
                ("P2", "p2", [2, 4, 6, 8]),
            ]
            for row in levels
        ],
        ignore_index=True,
    )
    if (d.full_w_total < -1e-6).any():
        raise ValueError("Original winner inconsistent")
    d.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    for name, fn in [("summary", summarize), ("losses", losses)]:
        pd.DataFrame(fn(d)).to_csv(
            out / f"{name}.csv", index=False, float_format="%.10g"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "cache", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.cache, args.out)
