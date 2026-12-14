"""P26. Measure both feet on the obstacle top after the first sustained load."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_long_report import ID, decide
from scripts.online.tri_slip_room import prepare


def measure(load, slip, failed, upright):
    ticks, n, sub, feet = load.shape
    if (
        (sub, feet) != (10, 2)
        or slip.shape != load.shape
        or failed.shape != upright.shape
        or failed.shape != (ticks, n)
    ):
        raise ValueError("Bad contact trace")
    if not all(np.isfinite(x).all() for x in [load, slip, upright]):
        raise ValueError("Nonfinite contact trace")

    def flat(x):
        return x.transpose(0, 2, 1, 3).reshape(-1, n, 2)

    live = ~np.logical_or.accumulate(failed, axis=0)
    force = flat(load)
    on = (force >= 20) & np.repeat(live, sub, axis=0)[..., None]
    start = on[:-2] & on[1:-1] & on[2:]
    length = len(on)
    first = np.where(start.any(0), start.argmax(0), length)
    t = first.min(1)
    i = np.arange(n)
    tie = (first[:, 0] == first[:, 1]) & (t < length)
    side = np.where(tie, force[t.clip(max=length - 1), i].argmax(1), first.argmin(1))
    other = 1 - side
    distance = np.where(on, flat(slip), 0).astype(float) * 2
    results = {
        "first_ms": np.where(t < length, 2 * t, np.nan),
        "side": np.where(t < length, side, -1),
        "tie": tie,
    }

    def valid(last):
        return (last < length) & live[last.clip(max=length - 1) // sub, i]

    def post(foot):
        k = first[i, foot]
        window = k + np.arange(10, 50)[:, None]
        return np.where(
            valid(k + 49), distance[window.clip(max=length - 1), i, foot].sum(0), np.nan
        )

    results["post_mm"] = post(side)
    results["second_post"] = post(other)
    results["sum_post"] = results["post_mm"] + results["second_post"]
    for end in (120, 192):
        if ticks < end:
            raise ValueError("Truncated follow-up")
        ok = live[end - 1] & (t + 2 < end * sub)
        results[f"fixed{end}"] = np.where(ok, distance[: end * sub].sum((0, 2)), np.nan)
        results[f"time{end}"] = np.where(ok, 2 * on[: end * sub].sum((0, 2)), np.nan)
    for ms in [400, 800]:
        w = ms // 2
        ok = valid(t + w - 1)
        window = (t + np.arange(w)[:, None]).clip(max=length - 1)
        x = distance[window, i]
        mask = on[window, i]
        total = x.sum((0, 2))
        duration = mask.sum((0, 2)) * 2
        both = first[i, other] + 2 < t + w
        ticks_in_window = (t // 10 + np.arange(ms // 20)[:, None]).clip(max=ticks - 1)
        tilt = np.degrees(np.arccos(upright[ticks_in_window, i].clip(-1, 1)))
        results[f"valid{ms}"] = ok.astype(int)
        for name, v in {
            "total": total,
            "lead": x[:, i, side].sum(0),
            "other": x[:, i, other].sum(0),
            "late": x[50:].sum((0, 2)),
            "duration": duration,
            "rate": total / np.maximum(duration, 1),
            "both": both.astype(float),
            "peak": tilt.max(0),
        }.items():
            results[f"{name}{ms}"] = np.where(ok, v, np.nan)
    return pd.DataFrame(results)


def extract(path, source):
    for (split, cm), g in source.groupby(["split", "cm"]):
        with np.load(path / f"{split}_{cm}.npz") as z:
            a = measure(*(z[k] for k in ("load", "slip", "failed", "upright")))
        n = len(a) // 6
        ids = g.pulse * n + g.trial * 6 + g.tile
        b = a.iloc[ids].reset_index(drop=True)
        for k in ["first_ms", "side", "tie", "post_mm"]:
            np.testing.assert_allclose(b[k], g[k], atol=1e-7, rtol=0)
        out = g[ID + ["passed192", "tilt_deg", "run"]].reset_index(drop=True)
        yield pd.concat([out, b], axis=1)


def compare(x, y):
    pd.testing.assert_frame_equal(x[ID[:-1]], y[ID[:-1]])
    valid = (x.side >= 0) & (y.side >= 0) & ~x.tie & ~y.tie
    switch = valid & (x.side != y.side)
    for terrain, mask in [("boxes", x.tile >= 2), ("stairs", x.tile < 2)]:
        for group, keep in [
            ("all", mask),
            ("switch", mask & switch),
            ("same", mask & valid & ~switch),
            ("A", mask & (x.split == "A")),
            ("B", mask & (x.split == "B")),
            ("passed", mask & x.passed192 & y.passed192),
        ]:
            a, b = x[keep], y[keep]
            for k in [
                "fixed120",
                "fixed192",
                "time120",
                "time192",
                "post_mm",
                "second_post",
                "sum_post",
                "tilt_deg",
                "first_ms",
                "passed192",
                *[
                    f"{key}{ms}"
                    for ms in [400, 800]
                    for key in [
                        "valid",
                        "total",
                        "lead",
                        "other",
                        "late",
                        "duration",
                        "rate",
                        "both",
                        "peak",
                    ]
                ],
            ]:
                ok = a[k].notna() & b[k].notna()
                if not ok.any():
                    continue
                u, v = a.loc[ok, k].astype(float), b.loc[ok, k].astype(float)
                diff = v - u
                by = diff.groupby([a.split, a.tile]).mean()
                yield {
                    "terrain": terrain,
                    "group": group,
                    "metric": k,
                    "n": len(a),
                    "pairs": len(diff),
                    "base": u.mean(),
                    "selected": v.mean(),
                    "delta": diff.mean(),
                    "up": (diff > 0).sum(),
                    "down": (diff < 0).sum(),
                    "templates_down": (by < 0).sum(),
                    "templates_up": (by > 0).sum(),
                }


def report(branches, pred):
    ids = {
        name: indices
        for name, indices, _ in decide(pred)
        if name in ("r32", "r48", "r64")
    }
    for run, d in branches.groupby("run"):
        z = d.sort_values(ID).reset_index(drop=True)
        pd.testing.assert_frame_equal(z[ID], pred[ID])
        policies = {
            name: z.iloc[6 * np.arange(len(idx)) + idx].reset_index(drop=True)
            for name, idx in ids.items()
        }
        for ref, name in [("r32", "r48"), ("r32", "r64"), ("r48", "r64")]:
            for row in compare(policies[ref], policies[name]):
                yield {"run": run, "reference": ref, "policy": name, **row}


def run(predictions, out, branches=None, first=None, repeat=None):
    out.mkdir(exist_ok=True, parents=True)
    pred = pd.read_csv(predictions, float_precision="round_trip")
    if branches:
        src = pd.read_csv(branches, float_precision="round_trip")
        data = pd.concat(
            [
                d
                for name, path in [("first", first), ("repeat", repeat)]
                for d in extract(path, prepare(src[src.run == name]))
            ],
            ignore_index=True,
        )
        data.to_csv(
            out / "feet.csv.gz",
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    data = pd.read_csv(out / "feet.csv.gz", float_precision="round_trip")
    pd.DataFrame(report(data, pred)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["predictions", "out", "--branches", "--first", "--repeat"]:
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
