"""Time profile of action disagreement. First decisions share all physical inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_feedback_collect import FACTORS
from scripts.online.tri_feedback_report import allocation


def run(root, folder, out, levels):
    frames = []
    first = []
    errors = []
    for level in levels:
        with np.load(root / "branches" / f"row{level}_150.npz") as f:
            z = dict(f)
        ref = pd.read_csv(root / "branches" / f"row{level}.csv")
        n = len(z["keep"])
        idx = (np.arange(5)[:, None] * n + np.flatnonzero(z["keep"])).T
        with np.load(folder / f"physical_{level}.npz") as f:
            target = f["target"][:, idx]
            obs = f["frame"][:, idx]
        np.testing.assert_allclose(obs[1:, ..., -29:], target[:-1], rtol=0, atol=1e-7)
        with np.load(folder / f"{level}_0.npz") as f:
            matrix = f["local"][:, idx].astype(float)
            local = matrix.mean(2)
            a = ref.loc[
                ref.index.repeat(5), ["row", "kind", "tick", "trial"]
            ].reset_index(drop=True)
            a["candidate"] = np.tile(np.arange(5), len(idx))
            a["query_changed"] = f["query_changed"][1, idx].ravel()
            a["center_mm"] = f["center_error"][1, idx].ravel() * 1000
            a["unknown"] = f["unknown"][1, idx].ravel()
            a["repeat"] = ((z["target"][1, idx] - target[1]) ** 2).mean(-1).ravel()
            for k in (0, 1, 2, 8, 16, 24, 32, 64, 120):
                a[f"mse{k}"] = matrix[1, :, :, k].ravel()
            a[list(FACTORS)] = allocation(matrix[1].reshape(-1, 128))
            first.append(a)
            np.testing.assert_allclose(
                f["target"][0, idx], target[0], rtol=0, atol=2e-5
            )
            fraction = f["query_changed"][:, idx].mean(2)
            center = f["center_error"][:, idx].mean(2)
            unknown = f["unknown"][:, idx].mean(2)
        sq = ((z["target"][:, idx] - target) ** 2).mean((2, 3))
        profile = {
            "repeat": sq,
            "center_mm": center * 1000,
            "query_changed": fraction,
            "unknown": unknown,
        }
        for k in (0, 1, 2, 16, 24, 120, 127):
            with np.load(folder / f"{level}_{k}.npz") as f:
                profile[f"live{k}"] = ((f["target"][:, idx] - target) ** 2).mean((2, 3))
        groups = ["all", *ref.kind.unique()]
        for group in groups:
            ix = (
                np.ones(len(ref), bool)
                if group == "all"
                else ref.kind.to_numpy() == group
            )
            frames.append(
                pd.DataFrame(
                    {
                        "level": level,
                        "group": group,
                        "step": np.arange(1, 33),
                        "n": ix.sum(),
                        **{k: v[:, ix].sum(1) for k, v in profile.items()},
                    }
                )
            )
            errors.append(local[:, ix].sum(1))
    first = pd.concat(first, ignore_index=True)
    first.to_csv(
        out / "second.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    data = []
    for label, m in [
        ("all", first),
        ("untreated", first[first.candidate == 0]),
        ("stable", first[first.repeat < 1e-6]),
        *first.groupby("kind"),
    ]:
        change = m.query_changed > 0
        by = m.groupby(["row", "kind"])[["mse0", "window"]].sum()
        drop = (m.window.sum() - by.window) / (m.mse0.sum() - by.mse0)
        data.append(
            {
                "group": label,
                "n": len(m),
                "changed": change.sum(),
                "changed_share": m[change].mse0.sum() / m.mse0.sum(),
                "changed_rms": np.sqrt(m[change].mse0.mean()),
                "stable_rms": np.sqrt(m[~change].mse0.mean()),
                "window": m.window.sum() / m.mse0.sum(),
                "drop_min": drop.min(),
                "drop_max": drop.max(),
                "body": m.body.sum() / m.mse0.sum(),
                "coordinates": m.coordinates.sum() / m.mse0.sum(),
                "query_only": 1 - m.mse16.mean() / m.mse0.mean(),
            }
        )
    pd.DataFrame(data).to_csv(out / "second.csv", index=False, float_format="%.10g")
    d = pd.concat(frames, ignore_index=True)
    x = pd.DataFrame(np.concatenate(errors), columns=[f"x{k}" for k in range(128)])
    tab = (
        pd.concat([d.drop(columns=["level"]), x], axis=1)
        .groupby(["group", "step"])
        .sum()
    )
    scores = tab[x.columns].to_numpy() / tab.n.to_numpy()[:, None]
    phi = allocation(scores)
    r = tab.drop(columns=x.columns)
    for k in r.columns.drop("n"):
        r[k] = r[k] / r.n
        if k.startswith("live") or k == "repeat":
            r[k] = np.sqrt(r[k])
    for j, factor in enumerate(FACTORS):
        r[factor] = np.divide(
            phi[:, j],
            scores[:, 0],
            out=np.full(len(phi), np.nan),
            where=scores[:, 0] > 1e-11,
        )
    r.to_csv(out / "time.csv", float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    args = p.parse_args()
    run(args.root, args.folder, args.out, args.rows)
