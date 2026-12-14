"""P30. Separate advance warning, event survival and course completion."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns

ORIGINS = ("wm", "p10", "p20", "p30")
ACTIONS = ["none", "left+", "left-", "right+", "right-"]
ROLL = ["roll+04", "roll-04", "roll+08", "roll-08", "roll+16", "roll-16"]


def table(z, expanded, wide=False):
    roll = (
        ["roll+24", "roll-24", "roll+32", "roll-32", "roll+40", "roll-40"]
        if wide
        else ROLL
    )
    actions = ACTIONS + (roll if expanded else []) + ["sham"]
    n = len(z["at"])
    a = len(actions)
    live = z["live"]
    idx = np.arange(a * n)
    if live.shape[1] != len(idx) or not live[0].all() or (live[1:] & ~live[:-1]).any():
        raise ValueError("Non-contiguous branches")
    start = np.tile(z["at"], a)
    end = live.sum(0) - 1
    d = pd.DataFrame(
        {
            "start": start,
            "trial": np.tile(z["trial"], a),
            "action": np.repeat(actions, n),
            "stop": start + end + 1,
        }
    )
    for key in ["passed", "failed", "tilt", "pit", "nearby_height", "low", "exited"]:
        d[key] = z[key][end, idx]
    if not (d.passed | d.failed | (d.stop == 1050)).all() or (d.stop > 1050).any():
        raise ValueError("Truncated physical follow-up")
    d["alive260"] = (d.stop > 260) | d.passed
    d["alive300"] = (d.stop > 300) | d.passed
    d["far"] = np.where(live, z["x"], -np.inf).max(0)
    d["actual32"] = d.failed & (d.stop - start <= 32)
    for name in ORIGINS:
        failed = z[name + "_failed"]
        r = returns(z[name + "_reward"], failed).reshape(a, n)
        d[name] = (r - r[0]).ravel()
        d[name + "_risk"] = failed.any(0)
    d["x4"] = d[list(ORIGINS)].mean(axis=1)
    if expanded:
        probe = z["right"]
        clock = start[None, :] + 1 + np.arange(len(probe))[:, None]
        active = live[: len(probe)] & (clock >= 210) & (clock <= 230)
        loaded = (probe[..., 3] >= 35) & active & (probe[..., 0] >= 2.119702)
        sustained = loaded[:-1] & loaded[1:]
        d["contact"] = sustained.any(0)
        d["contact_step"] = np.where(d.contact, start + 1 + sustained.argmax(0), np.nan)
        for k, field in enumerate(["x220", "y220", "z220", "load220"]):
            d[field] = np.where(d.stop >= 220, probe[219 - start, idx, k], np.nan)
        d["center_on_top"] = d.x220.between(2.119702, 2.325891) & (
            d.y220.between(3.406202, 3.718154) | d.y220.between(3.968154, 4.218901)
        )
    return d


def policy(d):
    x = d[d.action != "sham"].copy()
    x["oracle"] = x.passed.astype(int) * 2000 + x.stop
    for start, g in x.groupby("start"):
        for name in ["wm", "x4", "oracle"]:
            key = name
            y = g.loc[g.groupby("trial")[key].idxmax()]
            yield {
                "start": start,
                "policy": name,
                "n": len(y),
                "changed": y.action.ne("none").sum(),
                "roll": y.action.str.startswith("roll").sum(),
                "alive260": y.alive260.sum(),
                "alive300": y.alive300.sum(),
                "passed": y.passed.sum(),
                "max_stop": y.stop.max(),
                "mean_stop": y.stop.mean(),
            }


def source_table(z):
    stop = z["failed"].argmax(0)
    i = np.arange(len(stop))
    if not z["failed"].any(0).all():
        raise ValueError("Expected failures")
    d = pd.DataFrame({"trial": i, "stop": stop + 1})
    for k in ["tilt", "pit", "low", "nearby_height"]:
        d[k] = z[k][stop, i]
    for step in [200, 210, 215, 220, 225, 230]:
        for k, key in enumerate(["x", "y", "z"]):
            d[f"right_{key}{step}"] = z["feet"][step - 1, :, 1, k]
        d[f"load{step}"] = z["load"][step - 1, :, 1]
    return d


def run(base, expanded, wide, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(base / "source.npz") as z:
        source_table(z).to_csv(out / "baseline.csv", index=False)
    for name, folder in [("pitch", base), ("expanded", expanded), ("wide", wide)]:
        with np.load(folder / "forks.npz") as z:
            d = table(dict(z), name != "pitch", name == "wide")
        d.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")
        pd.DataFrame(policy(d)).to_csv(out / f"{name}_policies.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "expanded", "wide", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
