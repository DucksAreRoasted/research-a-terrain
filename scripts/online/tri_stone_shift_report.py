"""P31. Measure first and subsequent stone support independently of foot projection."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def onset(force, live, threshold=20, steps=3):
    # [control ticks, lanes, substeps, feet, rows]
    x = force.transpose(0, 2, 1, 3, 4).reshape(-1, len(live[0]), 2, 10)
    mask = (x >= threshold) & np.repeat(live, 10, axis=0)[..., None, None]
    sustained = mask[: len(mask) - steps + 1].copy()
    for offset in range(1, steps):
        sustained &= mask[offset : offset + len(sustained)]
    return np.where(sustained.any(0), sustained.argmax(0), -1)


def margin(points, top):
    lo, hi = top.min(-2), top.max(-2)
    xy = points[:, None, :2]
    return np.minimum(xy - lo[..., :2], hi[..., :2] - xy).min(-1).max(-1)


def read(path):
    mode, rep = path.stem.split("_")
    with np.load(path) as f:
        z = dict(f)
    live = z["live"]
    n = live.shape[1]
    if not live[0].all() or (live[1:] & ~live[:-1]).any():
        raise ValueError("Broken trajectory")
    length = live.sum(0)
    idx = np.arange(n)
    end = length - 1
    if not (z["passed"][end, idx] | z["failed"][end, idx] | (length == 1050)).all():
        raise ValueError("Censored simulation")
    tile = idx % len(z["shifts"])
    t = onset(z["force"], live)
    long = onset(z["force"], live, 35, 20)
    reached = (t >= 0).any(1)
    first = t[:, :, 0]
    d = pd.DataFrame(
        {
            "mode": mode,
            "repeat": int(rep),
            "cm": z["shifts"][tile],
            "trial": idx // len(z["shifts"]),
            "steps": length,
            "passed": z["passed"][end, idx],
            "alive260": length > 260,
            "alive300": length > 300,
            "first": reached[:, 0],
            "right": first[:, 1] >= 0,
            "left": first[:, 0] >= 0,
            "held": (long[:, :, 0] >= 0).any(1),
            "second": reached[:, 1],
            "third": reached[:, 2],
            "last_row": (reached * np.arange(1, 11)).max(1),
            "far": np.where(live, z["body"][..., 0], -np.inf).max(0),
        }
    )
    for k in range(10):
        a = t[:, :, k]
        d[f"row{k + 1}_ms"] = np.where(
            reached[:, k], np.where(a >= 0, a, np.inf).min(1) * 2, np.nan
        )
    top = z["tops"][tile, :15]
    for step in (200, 210, 215, 220):
        foot = z["feet"][step - 1, :, 1]
        d[f"right_y{step}"] = np.where(length >= step, foot[:, 1], np.nan)
        d[f"margin{step}"] = np.where(length >= step, 1000 * margin(foot, top), np.nan)
    for foot, side in enumerate(["left", "right"]):
        d[f"{side}_first_ms"] = np.where(
            first[:, foot] >= 0, 2 * first[:, foot], np.nan
        )
        d[f"{side}_held"] = long[:, foot, 0] >= 0
    for step in (240, 245, 250):
        foot = z["feet"][step - 1, :, 0]
        d[f"left_y{step}"] = np.where(length >= step, foot[:, 1], np.nan)
        d[f"left_margin{step}"] = np.where(
            length >= step, 1000 * margin(foot, top), np.nan
        )
    d["body_y200"] = z["body"][199, :, 1]
    d["inside"] = d.margin220 >= 0
    d["right_first"] = (first[:, 1] >= 0) & (
        (first[:, 0] < 0) | (first[:, 1] < first[:, 0])
    )
    return d


def summarize(d):
    keys = ["mode", "repeat", "cm", "trial"]
    if (
        d.duplicated(keys).any()
        or len(d) != 352
        or not d.groupby(keys[:3]).size().eq(8).all()
    ):
        raise ValueError("Expected eight paired trials per variant")
    for (mode, rep, cm), g in d.groupby(keys[:3]):
        yield {
            "mode": mode,
            "repeat": rep,
            "cm": cm,
            **{
                k: g[k].sum()
                for k in [
                    "inside",
                    "first",
                    "right_first",
                    "right",
                    "left",
                    "held",
                    "second",
                    "third",
                    "alive260",
                    "alive300",
                    "passed",
                ]
            },
            **{
                k: g[k].mean()
                for k in ["margin220", "right_y220", "body_y200", "steps", "far"]
            },
            "last_row": g.last_row.max(),
            "latest": g.steps.max(),
        }


def run(source, out):
    out.mkdir(exist_ok=True, parents=True)
    if source.is_dir():
        d = pd.concat(
            [
                read(source / f"{mode}_{rep}.npz")
                for mode in ["all", "first"]
                for rep in [0, 1]
            ],
            ignore_index=True,
        )
        source = out / "trials.csv"
        d.to_csv(source, index=False, float_format="%.17g")
    d = pd.read_csv(source, float_precision="round_trip")
    pd.DataFrame(summarize(d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
