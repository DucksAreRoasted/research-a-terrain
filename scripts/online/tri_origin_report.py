"""Phase sensitivity and equal-weight ensembling, with all five candidates held fixed."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_resolution_report import gains, run
from scripts.online.tri_shift_report import scores

GRID = ["base"] + [f"p{x}{y}" for x, y in product(range(4), repeat=2) if x or y]
SETS = {
    "mean16": GRID,
    "mean4": ["base", "p02", "p20", "p22"],
    "feat4": ["base", "feat02", "feat20", "feat22"],
    "gap4": ["base", "gap02", "gap20", "gap22"],
    "x4": ["base", "p10", "p20", "p30"],
    "y4": ["base", "p01", "p02", "p03"],
}
ARMS = list(dict.fromkeys(k for keys in SETS.values() for k in keys))


def ensemble(data):
    return {
        name: np.mean([data[k] for k in keys], axis=0) for name, keys in SETS.items()
    }


def load(path):
    d = gains(path, ARMS)
    return {"base": d["base"], **ensemble(d)}


def sensitivity(q, p):
    # Shape: origins, starting states, candidate sequences (sham excluded).
    best = q[:, :, :5].argmax(2)
    votes = (best[:, :, None] == np.arange(5)).sum(0)
    actual = p[np.arange(len(p)), best]
    value = q.mean(0)[:, :5].argmax(1)
    return pd.DataFrame(
        {
            "unanimous": votes.max(1) == len(q),
            "choices": (votes > 0).sum(1),
            "pair_flip": 1 - (votes * (votes - 1)).sum(1) / (len(q) * (len(q) - 1)),
            "base_flip": (best[1:] != best[0]).mean(0),
            "range": np.ptp(actual, axis=0),
            "avg_single": actual.mean(0),
            "mean_score": p[np.arange(len(p)), value],
            "baseline": actual[0],
            "max_possible": p[:, :5].max(1),
        }
    )


def same_distance(root, ref):
    for split in ["dev", "test"]:
        center = gains(root / f"{split}_0.npz", ARMS)
        original = center["base"][:, :5].argmax(1)
        for cm in [-2, -1, 1, 2]:
            moved = gains(root / f"{split}_{cm}.npz", ARMS)["base"][:, :5].argmax(1)
            phase = center[f"p{(-cm) % 4}0"][:, :5].argmax(1)
            _, p = scores(ref / f"{split}_0_0.npz")
            i = np.arange(len(p))
            for group, m in [
                ("all", i),
                ("stairs", i[i % 6 < 2]),
                ("boxes", i[i % 6 >= 2]),
            ]:
                a = moved[m] != original[m]
                b = phase[m] != original[m]
                yield {
                    "split": split,
                    "group": group,
                    "cm": cm,
                    "n": len(m),
                    "geometry": a.sum(),
                    "origin": b.sum(),
                    "both": (a & b).sum(),
                    "same_new": (a & b & (phase[m] == moved[m])).sum(),
                    "phase_cost": (p[m, phase[m]] - p[m, original[m]]).mean(),
                }


def audit(root, ref, out):
    pd.DataFrame(same_distance(root, ref)).to_csv(
        out / "equal_shift.csv", index=False, float_format="%.10g"
    )
    frames = []
    singles = []
    for split in ("dev", "test"):
        for cm in [0, -2, -1, 1, 2]:
            d = gains(root / f"{split}_{cm}.npz", ARMS)
            for repeat in [0, 1]:
                _, p = scores(ref / f"{split}_{cm}_{repeat}.npz")
                for name, keys in SETS.items():
                    q = np.stack([d[k] for k in keys])
                    a = sensitivity(q, p)
                    a["tile"] = a.index % 6
                    a["trial"] = a.index // 6
                    frames.append(
                        a.assign(split=split, cm=cm, repeat=repeat, rule=name)
                    )
                for k in GRID:
                    win = d[k][:, :5].argmax(1)
                    singles.append(
                        {
                            "split": split,
                            "cm": cm,
                            "repeat": repeat,
                            "origin": k,
                            "gain": p[np.arange(len(p)), win].mean(),
                            "flips": (win != d["base"][:, :5].argmax(1)).sum(),
                        }
                    )
    f = pd.concat(frames, ignore_index=True)
    f.to_csv(
        out / "sensitivity.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    for (split, repeat, rule), x in f.groupby(["split", "repeat", "rule"]):
        y = x[x.cm != 0]
        for label, g in [
            ("original", x[x.cm == 0]),
            ("translated", y),
            ("boxes", y[y.tile >= 2]),
            ("stairs", y[y.tile < 2]),
        ]:
            rows.append(
                {
                    "split": split,
                    "repeat": repeat,
                    "rule": rule,
                    "group": label,
                    "n": len(g),
                    "any_flip": (~g.unanimous).sum(),
                    "large": (g.range > 0.005).sum(),
                    "large02": (g.range > 0.02).sum(),
                    **g[
                        [
                            "pair_flip",
                            "base_flip",
                            "range",
                            "avg_single",
                            "mean_score",
                            "baseline",
                            "max_possible",
                        ]
                    ]
                    .mean()
                    .to_dict(),
                }
            )
    pd.DataFrame(rows).to_csv(
        out / "sensitivity.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(singles).to_csv(out / "single.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "ref", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.ref, args.out, loader=load)
    audit(args.root, args.ref, args.out)
