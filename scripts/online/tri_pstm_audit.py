"""Separate PSTM reconstruction from spatial sampling using matched, frozen P3 states."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def front(x, z, h):
    # x is relative to collision front. Report first low-to-high pair, no extrapolation.
    high = z >= h / 2
    rising = (
        (~high[..., :-1])
        & high[..., 1:]
        & np.isfinite(z[..., 1:])
        & np.isfinite(z[..., :-1])
    )
    mid = (x[..., :-1] + x[..., 1:]) / 2
    return np.where(
        rising.any(-1),
        np.take_along_axis(mid, rising.argmax(-1)[..., None], -1)[..., 0],
        np.nan,
    )


def metrics(xy, z, lines, geom):
    edge, h, dy, w = geom
    x = xy[:, 0] - edge
    y = xy[:, 1] - (4 + dy)
    inside = ((abs(y) <= w / 2) & (x <= 0.4)) if w else np.ones(len(x), bool)
    top = inside & (x >= 0)
    valid = np.isfinite(z)
    error = abs(z - h * top)

    # Restrict to columns inside the obstacle's lateral span near the front.
    def cols(v):
        return v.reshape(2, 7, 7).transpose(0, 2, 1).reshape(14, 7)

    a = cols(x)
    support = (abs(cols(y)) <= w / 2) if w else np.ones_like(a, bool)
    crosses = (a[:, :-1] < 0) & (a[:, 1:] >= 0) & support[:, :-1] & support[:, 1:]
    ok = crosses.any(1)
    ideal = front(a, cols(h * top), h)[ok]
    observed = front(a, cols(z), h)[ok]
    dense = front(np.broadcast_to(np.arange(-15, 16) / 100, lines.shape), lines, h)

    def midpoint(v):
        return np.nanmedian(v) if np.isfinite(v).any() else np.nan

    plateau = lines[:, 20:]
    return {
        "valid": valid.sum(),
        "top_cells": top.sum(),
        "known_top": (valid & top).sum(),
        "incorrect": (valid & ((z >= h / 2) != top)).sum(),
        "abs_sum": np.nansum(error[valid]),
        "dense_valid": np.isfinite(lines).sum(),
        "dense_height_mae": np.nanmean(abs(plateau - h)),
        "dense_edge": midpoint(dense),
        "ideal_edge": midpoint(ideal),
        "window_edge": midpoint(observed),
        "eligible_cols": ok.sum(),
        "detected_cols": np.isfinite(observed).sum(),
    }


def measure(root):
    with np.load(root / "center.npz") as f:
        original = f["scan"]
    rows = []
    for path in sorted(root.glob("*.npz")):
        with np.load(path) as f:
            d = dict(f)
        for i in np.flatnonzero(d["keep"]):
            if i % 6 < 2 and path.stem in ("left", "right", "narrow"):
                continue
            values = metrics(
                *(d[k][i].astype(float) for k in ("xy", "z", "lines", "geom"))
            )
            values["truth_x"] = d["geom"][i, 0]
            for j, points in enumerate(d["edge"][i]):
                finite = points[np.isfinite(points[:, 0]), 0]
                values[f"count{j}"] = len(finite)
                values[f"refine{j}"] = (
                    float(np.median(finite)) if len(finite) else np.nan
                )
            rows.append(
                dict(
                    anchor=i % 6,
                    trial=i // 6,
                    edit=path.stem,
                    scan_delta=abs(d["scan"][i] - original[i]).max(),
                    **values,
                )
            )
    return pd.DataFrame(rows)


def report(d):
    out = []
    for edit, g in d.groupby("edit"):
        row = {
            "edit": edit,
            "n": len(g),
            "coverage": g.valid.sum() / (98 * len(g)),
            "top_coverage": g.known_top.sum() / g.top_cells.sum(),
            "class_error": g.incorrect.sum() / g.valid.sum(),
            "height_mae_mm": 1000 * g.abs_sum.sum() / g.valid.sum(),
            "dense_coverage": g.dense_valid.sum() / (93 * len(g)),
            "plateau_mae_mm": 1000 * g.dense_height_mae.mean(),
            "columns": g.eligible_cols.sum(),
            "found": g.detected_cols.sum(),
            "unchanged": (g.scan_delta <= 0.001).sum(),
            "window_vs_ideal_mm": 1000 * (g.window_edge - g.ideal_edge).abs().mean(),
        }
        for name in (
            "dense_edge",
            "ideal_edge",
            "window_edge",
            "refine0",
            "refine1",
            "refine2",
        ):
            err = (
                g[name] - (g.truth_x if name.startswith("refine") else 0)
            ).abs() * 1000
            row[name + "_n"] = err.count()
            row[name + "_mae"] = err.mean()
            row[name + "_p95"] = err.quantile(0.95)
        for j in range(3):
            name = f"refine{j}"
            row[f"cols{j}"] = g[f"count{j}"].sum()
            if edit in ("near", "far"):
                ref = d[d.edit == "center"].set_index(["anchor", "trial"])[name]
                offset = -0.02 if edit == "near" else 0.02
                diff = g.set_index(["anchor", "trial"])[name] - ref - offset
                row[name + "_shift_mae_mm"] = 1000 * diff.abs().mean()
                row[name + "_correct_direction"] = (
                    (diff + offset) * offset > 1e-7
                ).sum()
                row[name + "_paired"] = diff.count()
        out.append(row)
    return pd.DataFrame(out)


def matched(d, scores):
    keys = ["anchor", "trial"]
    # Same central winner on every edit. Never re-optimize using physical outcomes.
    table = (
        scores[scores.pulse < 5]
        .set_index([*keys, "edit", "pulse"])[["wm", "physics"]]
        .unstack()
    )
    gain = table.physics.sub(table.physics[0], axis=0)
    wm = table.wm.sub(table.wm[0], axis=0)
    winner = wm.xs("center", level="edit").idxmax(axis=1)
    chosen = pd.concat(
        [gain.stack().rename("gain"), wm.stack().rename("prediction")], axis=1
    ).reset_index()
    chosen = chosen.merge(
        winner.rename("pulse").reset_index(), on=[*keys, "pulse"], validate="m:1"
    )
    ref = (
        chosen[chosen.edit == "center"]
        .set_index(keys)[["gain", "prediction"]]
        .add_prefix("base_")
    )
    cases = d.merge(chosen, on=[*keys, "edit"], validate="1:1").join(ref, on=keys)
    cases = cases[cases.edit.isin(["near", "far"]) & (cases.pulse != 0)].copy()
    cases["unchanged"] = cases.scan_delta <= 0.001
    cases["abs_shift"] = (cases.gain - cases.base_gain).abs()
    cases["flip"] = ((cases.gain > 0.005) & (cases.base_gain < -0.005)) | (
        (cases.gain < -0.005) & (cases.base_gain > 0.005)
    )
    cases["bias"] = cases.prediction - cases.gain
    return (
        cases.groupby(["edit", "unchanged"])
        .agg(
            n=("trial", "size"),
            shift=("abs_shift", "mean"),
            flips=("flip", "sum"),
            bias=("bias", "mean"),
        )
        .reset_index()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    for split in ("dev", "test"):
        data = measure(args.root / split)
        dest = args.out / split
        dest.mkdir(exist_ok=True, parents=True)
        summary = report(data)
        changes = matched(data, pd.read_csv(args.evidence / split / "scores.csv"))
        for name, df in [
            ("cases", data),
            ("summary", summary),
            ("front_edits", changes),
        ]:
            df.to_csv(dest / f"{name}.csv", index=False, float_format="%.10f")
        print(
            split,
            summary[summary.edit.isin(["center", "near", "far"])].T,
            changes,
            sep="\n",
        )
