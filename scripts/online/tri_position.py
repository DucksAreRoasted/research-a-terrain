"""Post-hoc audit of P17 swaps against collision geometry and physical touchdown."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research_a.online.terrain_course import TerrainCourse, stage_specs
from scripts.online.tri_value_phase import onset, realized


def distances(z, valid, dx, threshold):
    edge = valid[..., 1:] & valid[..., :-1] & (abs(np.diff(z, axis=-1)) >= threshold)
    mid = (dx[1:] + dx[:-1]) / 2
    return np.where(edge, mid, np.inf).min(axis=(-1, -2))


def query(surface, xy, offsets):
    pts = xy[:, None, None, :] + offsets
    z, ok = surface.query(torch.as_tensor(pts, dtype=torch.float32))
    return z.numpy(), ok.numpy()


def spread(target, idx, base, alive):
    diff = target[:, idx].astype(float) - target[:, base]
    e = (diff**2).mean(2)
    valid = alive & (np.arange(len(e))[:, None] >= 12)
    return np.sqrt((e * valid).sum(0) / np.maximum(valid.sum(0), 1)) * np.where(
        valid.any(0), 1000, np.nan
    )


def audit(x, folder, level, offset):
    atlas = TerrainCourse(
        [
            (name, replace(cfg, seed=cfg.seed + offset))
            for name, cfg in stage_specs("D", "validation", [level], box_layout="v2")
        ]
    )
    surface = atlas.lookup("cpu")
    with np.load(folder / "branches" / f"row{level}_150.npz") as f:
        z = dict(f)
    n = len(z["keep"])
    index = np.flatnonzero(z["keep"])
    ref = pd.DataFrame(
        {
            "kind": [atlas.specs[k % 6][1].kind for k in z["lanes"][index]],
            "tick": z["ticks"][index],
            "trial": z["lanes"][index] // 6,
            "base": index,
        }
    )
    d = x.merge(ref, on=["kind", "trial", "tick"], validate="1:1")
    if len(d) != len(x):
        raise ValueError("Missing forks")
    base = d.pop("base").to_numpy()
    idx = base + n * d.pulse.to_numpy()
    for prefix, field in [("", "physics"), ("wm_", "gain")]:
        r = realized(z[prefix + "reward"], z[prefix + "failed"]).sum(0)
        np.testing.assert_allclose(r[idx] - r[base], d[field], atol=2e-6, rtol=0)
    with np.load(folder / "factor" / f"row{level}.npz") as f:
        pos = f["state"][z["ticks"][base], z["lanes"][base], :2]
    d["local_x"] = pos[:, 0] - atlas.origins[z["lanes"][base] % 6, 0]
    dx = np.arange(101) / 100
    offsets = np.stack(np.meshgrid(dx, [-0.10, 0, 0.10]), -1)
    heights, ok = query(surface, pos, offsets)
    for cm in [2, 4, 6]:
        a = distances(heights, ok, dx, cm / 100)
        d[f"front{cm}"] = np.where(np.isfinite(a), a, np.nan)
    d["covered"] = ok.all((1, 2))
    failed = np.logical_or.reduce(
        [z[p + "failed"][:, i] for p in ("", "wm_") for i in (base, idx)]
    )
    d["ended"] = failed.any(0)
    alive = ~np.logical_or.accumulate(failed, axis=0)
    for prefix, label in [("", "physical"), ("wm_", "model")]:
        d[label + "_mrad"] = spread(z[prefix + "target"], idx, base, alive)
    for label, i in [("base", base), ("picked", idx)]:
        loaded = z["loaded"][:, i]
        done = z["failed"][:, i]
        t = onset(loaded, done, 1)
        d[label + "_step"] = np.where(t < 32, t + 1, np.nan)
        d[label + "_air3"] = np.where((a := onset(loaded, done, 3)) < 32, a + 1, np.nan)
        j = np.minimum(t, 31)
        foot = (
            loaded[j, np.arange(len(i))] & ~loaded[j - 1, np.arange(len(i))]
        ).argmax(1)
        d[label + "_foot"] = np.where(t < 32, foot, -1)
        own = onset(
            loaded[
                np.arange(32)[:, None], np.arange(len(i)), (d.pulse.to_numpy() - 1) // 2
            ][:, :, None],
            done,
            1,
        )
        d[label + "_own"] = np.where(own < 32, own + 1, np.nan)
        xy = z["feet"][j, i, foot, :2]
        d[label + "_dx"] = np.where(t < 32, xy[:, 0] - pos[:, 0], np.nan)
        offsets = np.stack(
            np.meshgrid(np.arange(-10, 11) / 100, np.arange(-5, 6) / 100), -1
        )
        h, valid = query(surface, xy, offsets)
        d[label + "_range"] = np.where(
            (t < 32) & valid.all((1, 2)), np.ptp(h, axis=(1, 2)), np.nan
        )
    d["delta"] = d.physics * (d.keep_net_75.astype(int) - d.keep_raw_75.astype(int))
    d["swap"] = np.select(
        [d.keep_net_75 & ~d.keep_raw_75, d.keep_raw_75 & ~d.keep_net_75],
        ["in", "out"],
        "same",
    )
    return d


def summarize(d):
    for split, g in d.groupby("split"):
        for group, x in [
            ("all", g),
            ("300", g[g.tick == 300]),
            ("rest", g[g.tick != 300]),
            ("nonterminal", g[~g.ended]),
            ("near", g[g.front4 <= 0.30]),
            ("not_near", g[(g.front4 > 0.30) | (g.front4.isna() & g.covered)]),
            ("touch_edge", g[g.base_range >= 0.04]),
            ("touch_level", g[g.base_range < 0.04]),
            *g.groupby("kind"),
        ]:
            for swap, m in [("any", x), *x.groupby("swap")]:
                if m.empty:
                    continue
                yield {
                    "split": split,
                    "group": group,
                    "swap": swap,
                    "n": len(m),
                    "ended": m.ended.sum(),
                    "delta": m.delta.sum(),
                    "gain": m.physics.mean(),
                    "near": (m.front4 <= 0.30).sum(),
                    "edge": (m.base_range >= 0.04).sum(),
                    "no_touch": m.base_step.isna().sum(),
                    **{
                        k: m[k].median()
                        for k in [
                            "local_x",
                            "base_step",
                            "picked_step",
                            "base_air3",
                            "physical_mrad",
                            "model_mrad",
                            "score_down",
                        ]
                    },
                }


def matched(d):
    for split, g in d.groupby("split"):
        for scope, key in [("route", "trial"), ("time", "tick")]:
            for cm in [2, 4, 6]:
                for radius in [0.2, 0.3, 0.4]:
                    x = g[g.covered].copy()
                    x["near"] = x[f"front{cm}"] <= radius
                    x["timing_shift"] = abs(x.base_step - x.picked_step)
                    x["high"] = (x.physics > 0.02).astype(float)
                    x["absolute_error"] = abs(x.gain - x.physics)
                    cols = [
                        "physics",
                        "absolute_error",
                        "high",
                        "base_step",
                        "base_air3",
                        "timing_shift",
                        "physical_mrad",
                        "model_mrad",
                        "delta",
                    ]
                    v = (
                        x.groupby(["kind", "row", key, "near"])[cols]
                        .mean()
                        .unstack("near")
                    )
                    if len(v.columns.levels[-1]) < 2:
                        continue
                    diff = v.xs(True, level=-1, axis=1) - v.xs(False, level=-1, axis=1)
                    for field in cols:
                        a = diff[field].dropna()
                        if len(a):
                            yield {
                                "split": split,
                                "scope": scope,
                                "cm": cm,
                                "radius": radius,
                                "field": field,
                                "pairs": len(a),
                                "mean": a.mean(),
                                "median": a.median(),
                                "positive": (a > 0).sum(),
                                "negative": (a < 0).sum(),
                            }


def run(root, decisions, out):
    d = pd.read_csv(decisions)
    frames = []
    for split, x in d.groupby("split"):
        folder = root / split.lower()
        offset = (
            0
            if split == "P2"
            else json.loads((folder / "veto_protocol.json").read_text())["offset"]
        )
        for level, y in x.groupby("row"):
            frames.append(audit(y, folder, level, offset))
    a = pd.concat(frames, ignore_index=True)
    out.mkdir(exist_ok=True, parents=True)
    a.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(matched(a[a.tick != 300])).to_csv(
        out / "without300.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(matched(a)).to_csv(
        out / "matched.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(summarize(a)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "decisions", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.decisions, args.out)
