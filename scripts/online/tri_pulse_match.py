"""Compare paired physical and imagined responses to the same initial displacement."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_pulse_collect import CASES
from scripts.online.tri_pulse_report import groups
from scripts.online.tri_value_phase import realized


def response(x, keep):
    def lanes(a):
        return a.reshape(32, 6, len(keep), *a.shape[2:])[:, :, keep].astype(float)

    def diff(a):
        return (a[:, 1:] - a[:, :1]).reshape(32, -1, *a.shape[3:])

    target = diff(lanes(x["target"]))
    cell = lanes(x["cell"])[:, 1:].reshape(32, -1)
    step = np.where(cell.any(0), cell.argmax(0) + 1, 33)
    gain = diff(lanes(realized(x["reward"], x["failed"]))).sum(0)
    return target, step, gain


BANDS = ((2, 4), (5, 8), (9, 16), (17, 32))


def pair(ref, keep, physical, models):
    p, pt, pg = response(physical, keep)
    d = pd.concat([ref[["row", "kind", "tick", "trial"]]] * 5, ignore_index=True)
    d["type"] = np.repeat(["input", "input", "direct", "direct", "sham"], len(ref))
    d["lane"] = np.repeat(range(1, 6), len(ref))
    d["pt"] = pt
    d["pg"] = pg

    def energy(a):
        return (a[1:] ** 2).mean((0, 2))

    d["physical"] = energy(p)
    d["p32"] = (p[-1] ** 2).mean(1)
    for name, x in models.items():
        np.testing.assert_allclose(
            physical["target"][0], x["target"][0], atol=2e-7, rtol=0
        )
        m, mt, mg = response(x, keep)
        if name == "normal":
            d["mt"] = mt
            d["m32"] = (m[-1] ** 2).mean(1)
            d["mg"] = mg
        for lo, hi in BANDS:
            sl = slice(lo - 1, hi)
            d[f"zero_{hi}"] = (p[sl] ** 2).mean((0, 2))
            d[f"{name}_{hi}"] = ((p[sl] - m[sl]) ** 2).mean((0, 2))
        d[name] = energy(m)
        d[name + "_err"] = energy(p - m)
        d[name + "_gain_err"] = abs(pg - mg)
    return d


def summarize(d):
    for (milli, seed, run, source), f in d.groupby(["milli", "seed", "run", "type"]):
        for group, g in groups(f):
            hit = (g.pt < 33) & (g.mt < 33)
            route = g.groupby(["row", "kind", "trial"])[
                ["normal", "physical", "normal_err", "fixed_cells_err"]
            ].mean()
            a = {
                "milli": milli,
                "seed": seed,
                "run": run,
                "type": source,
                "group": group,
                "n": len(g),
                "routes": len(route),
                "wm_larger_routes": (route.normal > route.physical).sum(),
                "wm_larger": (g.normal > g.physical).mean(),
                "wm_only": (g.mt < g.pt).where(g.pt == 33, False).sum(),
                "phys_only": ((g.mt == 33) & (g.pt < 33)).sum(),
                "both": hit.sum(),
                "same_step": ((g.pt == g.mt) & hit).sum(),
                "phys_first": (g.pt < g.mt).sum(),
                "wm_first": (g.mt < g.pt).sum(),
                "wm_gain": g.mg.mean(),
                "phys_gain": g.pg.mean(),
                "wm_abs": g.mg.abs().mean(),
                "phys_abs": g.pg.abs().mean(),
                "fixed_better_routes": (route.fixed_cells_err < route.normal_err).sum(),
            }
            for field in [
                "physical",
                "normal",
                "fixed_cells",
                "p32",
                "m32",
                "normal_err",
                "fixed_cells_err",
            ]:
                a[field] = np.sqrt(g[field].mean())
            for field in ["normal_gain_err", "fixed_cells_gain_err"]:
                a[field] = g[field].mean()
            for model in ("normal", "fixed_cells"):
                for _, hi in BANDS:
                    base = g[f"zero_{hi}"].sum()
                    a[f"{model}_skill_{hi}"] = (
                        1 - g[f"{model}_{hi}"].sum() / base if base else np.nan
                    )
            yield a


def run(root, out):
    rows = []
    for level in (1, 3, 5, 7, 9):
        ref = pd.read_csv(root / "branches" / f"row{level}.csv")
        with np.load(root / "branches" / f"row{level}_150.npz") as z:
            keep = z["keep"]
            np.testing.assert_array_equal(z["ticks"][keep], ref.tick)
            np.testing.assert_array_equal(z["lanes"][keep] // 6, ref.trial)
        for milli, seed in CASES:
            models = {}
            for arm in ["normal", "fixed_cells"]:
                with np.load(root / "p12" / f"{level}_{milli}_{seed}_{arm}.npz") as x:
                    models[arm] = dict(x)
            for i in [1, 2, 3] if (milli, seed) == CASES[0] else [1]:
                folder = root / "p13" / ("" if i == 1 else f"r{i}")
                with np.load(folder / f"{level}_{milli}_{seed}_normal.npz") as x:
                    if x["failed"].reshape(32, 6, -1)[:, :, keep].any():
                        raise ValueError("Physical trajectory terminated")
                    rows.append(
                        pair(ref, keep, dict(x), models).assign(
                            milli=milli, seed=seed, run=i
                        )
                    )
    d = pd.concat(rows, ignore_index=True)
    out.mkdir(exist_ok=True, parents=True)
    d.to_csv(
        out / "paired.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(summarize(d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.out)
