"""P23: paired closed-loop physical choices, local progress and same-foot slip."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_support_report import landing

KEY = ["split", "trial", "tile", "cm"]
ORIGINS = ["wm", "p10", "p20", "p30"]


def read(folder, split, cm, repeat=False):
    meta = json.loads((folder / f"{split}.json").read_text())
    ok = np.array(meta["eligible"])
    n = len(ok)
    with np.load(folder / f"{split}_{cm}.npz") as z:
        data = {k: z[k] for k in z.files}
    done = data["failed"]
    if done.shape != (192, 6 * n):
        raise ValueError("Incomplete run")
    args = [data[k] for k in ["load", "slip", "failed", "margin", "outside", "upright"]]
    d = landing(*args)
    d["overhang"] = d.overhang.astype(np.float64)
    for t in [10, 40]:
        d[f"post{t}"] = landing(*args, threshold=t).post_mm
    d["cm"] = cm
    d["split"] = split
    d["trial"] = d.index % n // 6
    d["tile"] = d.index % 6
    d["pulse"] = d.index // n
    front = np.array(meta["templates"])[d.tile, 0] + cm / 100

    def gain(r):
        return r - np.tile(r[:n], 6)

    for h in [32, 96, 192]:
        d[f"gain{h}"] = gain(returns(data["reward"][:h], done[:h]))
        d[f"passed{h}"] = (~done[:h].any(0)) & (data["x"][h - 1] >= front + 0.5)
    d["survived"] = ~done.any(0)
    for k in ORIGINS[:1] if repeat else ORIGINS:
        d[k] = gain(returns(data[k + "_reward"], data[k + "_failed"]))
        np.testing.assert_allclose(d[k].to_numpy()[-n:], 0, atol=2e-5)
    return d[np.tile(ok, 6)].copy()


def decide(bank):
    if list(bank.columns) != ORIGINS or not np.isfinite(bank.to_numpy()).all():
        raise ValueError("Forecast inputs only")
    a = bank.to_numpy().reshape(-1, 6, 4)[:, :5]
    raw, avg = a[:, :, 0], a.mean(2)
    r, x = raw.argmax(1), avg.argmax(1)
    return {
        "raw": r,
        "x4": x,
        "raw_on_x4": np.where(x > 0, 1 + raw[:, 1:].argmax(1), 0),
        "x4_on_raw": np.where(r > 0, 1 + avg[:, 1:].argmax(1), 0),
        "none": np.zeros(len(a), int),
        "sham": np.full(len(a), 5, int),
        **{f"single{k}": a[:, :, k].argmax(1) for k in range(4)},
    }


def choices(data):
    z = data.sort_values(KEY + ["pulse"]).reset_index(drop=True)
    if z.duplicated(KEY + ["pulse"]).any() or not z.groupby(KEY).size().eq(6).all():
        raise ValueError("Need six branches per window")
    np.testing.assert_array_equal(z.pulse, np.tile(np.arange(6), len(z) // 6))
    c = decide(z[ORIGINS])
    centers = z.iloc[::6][KEY].reset_index(drop=True)
    centers["x4"] = c["x4"]
    anchors = centers[centers.cm == 0].drop(columns="cm")
    c["frozen"] = (
        centers.drop(columns="x4")
        .merge(anchors, on=KEY[:-1], how="left", validate="m:1")
        .x4.to_numpy()
    )
    return {
        name: z.iloc[6 * np.arange(len(ids)) + ids].reset_index(drop=True)
        for name, ids in c.items()
    }


def summarize(data, run):
    c = choices(data)
    x = c["x4"]
    for name in ["raw", "none", "sham", "frozen", "raw_on_x4", "x4_on_raw", "random"]:
        a = c["none"] if name == "sham" else x
        b = (
            c[name]
            if name != "random"
            else pd.concat([c[f"single{k}"] for k in range(4)])
            .groupby(level=0)
            .mean(numeric_only=True)
        )
        for split in ["all", "A", "B"]:
            sub = x if split == "all" else x[x.split == split]
            m = sub[sub.cm != 0]
            for group, g in [
                ("all", m),
                ("boxes", m[m.tile >= 2]),
                ("stairs", m[m.tile < 2]),
                ("original", sub[sub.cm == 0]),
            ]:
                y, z = a.loc[g.index], b.loc[g.index]
                row = {
                    "run": run,
                    "split": split,
                    "control": name,
                    "group": group,
                    "n": len(g),
                }
                for field in [
                    "gain32",
                    "gain192",
                    "passed96",
                    "passed192",
                    "survived",
                    "hit",
                ]:
                    row[field] = y[field].mean()
                    row[field + "_ref"] = z[field].mean()
                if name == "raw":
                    for selected, sample in [("raw", z), ("x4", y)]:
                        for method, score in [
                            ("raw", sample.wm),
                            ("x4", sample[ORIGINS].mean(axis=1)),
                        ]:
                            err = score - sample.gain32
                            prefix = f"{selected}_by_{method}"
                            row[prefix + "_bias"] = err.mean()
                            row[prefix + "_mae"] = err.abs().mean()
                if name != "random":
                    row.update(
                        changes=(y.pulse != z.pulse).sum(),
                        gained=(y.passed192 & ~z.passed192).sum(),
                        lost=(z.passed192 & ~y.passed192).sum(),
                        active=(y.pulse != 0).sum(),
                        active_ref=(z.pulse != 0).sum(),
                    )
                    for field in [
                        "post_mm",
                        "post10",
                        "post40",
                        "impact_mm",
                        "overhang",
                        "load_ms",
                        "slip_mm",
                    ]:
                        keep = y[field].notna() & z[field].notna()
                        row[field + "_pairs"] = keep.sum()
                        row[field] = y[field][keep].mean()
                        row[field + "_ref"] = z[field][keep].mean()
                    valid = y.post_mm.notna() & z.post_mm.notna()
                    row["changed_pairs"] = (valid & (y.pulse != z.pulse)).sum()
                    row["same_foot_pairs"] = (valid & (y.side == z.side)).sum()
                    row["post_same_delta"] = (y.post_mm - z.post_mm)[
                        valid & (y.side == z.side)
                    ].mean()
                yield row


def differences(data, run):
    c = choices(data)
    for control in ["raw", "frozen", "none", "sham"]:
        a = c["none"] if control == "sham" else c["x4"]
        b = c[control]
        y = a[KEY].copy()
        y["switch"] = np.select(
            [
                (a.pulse == 0) & (b.pulse > 0),
                (a.pulse > 0) & (b.pulse == 0),
                a.pulse != b.pulse,
            ],
            ["skip", "start", "replace"],
            "same",
        )
        y["both"] = a.post_mm.notna() & b.post_mm.notna()
        y["same_foot"] = y.both & (a.side == b.side)
        for k in [
            "gain32",
            "gain192",
            "passed96",
            "passed192",
            "post_mm",
            "overhang",
            "hit",
            "slip_mm",
        ]:
            y[k] = a[k].astype(float) - b[k].astype(float)
        y["control"] = control
        y["run"] = run
        yield y[y.cm != 0]


def aggregate(d):
    for (run, control), g in d.groupby(["run", "control"]):
        for name, m in [
            ("all", g),
            ("same_foot", g[g.same_foot]),
            ("boxes", g[g.tile >= 2]),
            ("stairs", g[g.tile < 2]),
            *g.groupby("switch"),
        ]:
            for k in [
                "gain32",
                "gain192",
                "passed96",
                "passed192",
                "post_mm",
                "overhang",
                "hit",
                "slip_mm",
            ]:
                by = m.groupby(["split", "tile"])[k].agg(["sum", "count"])
                v = m[k].dropna()
                if v.empty:
                    continue
                drop = (v.sum() - by["sum"]) / (len(v) - by["count"]).replace(0, np.nan)
                yield {
                    "run": run,
                    "control": control,
                    "subset": name,
                    "metric": k,
                    "n": len(v),
                    "delta": v.mean(),
                    "positive": (v > 0).sum(),
                    "negative": (v < 0).sum(),
                    "templates_up": (by["sum"] > 0).sum(),
                    "templates_down": (by["sum"] < 0).sum(),
                    "drop_min": drop.min(),
                    "drop_max": drop.max(),
                }


def report(data, out):
    paired = []
    rows = []
    for run, x in data.groupby("run"):
        rows.extend(summarize(x, run))
        paired.extend(differences(x, run))
    pd.DataFrame(aggregate(pd.concat(paired, ignore_index=True))).to_csv(
        out / "paired.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, float_format="%.10g")


def run(root, out, repeat=None):
    out.mkdir(exist_ok=True, parents=True)
    chunks = []
    for split in ["A", "B"]:
        for cm in [0, -2, -1, 1, 2]:
            x = read(root, split, cm)
            chunks.append(x.assign(run="first"))
            if repeat:
                y = read(repeat, split, cm, True)
                np.testing.assert_array_equal(y[KEY + ["pulse"]], x[KEY + ["pulse"]])
                np.testing.assert_allclose(x.wm, y.wm, atol=2e-5, rtol=0)
                y[ORIGINS] = x[ORIGINS]
                chunks.append(y.assign(run="repeat"))
    d = pd.concat(chunks, ignore_index=True)
    d.to_csv(
        out / "branches.csv.gz",
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "mtime": 0},
    )
    report(d, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--repeat", type=Path)
    args = p.parse_args()
    if args.source.is_file():
        args.out.mkdir(exist_ok=True, parents=True)
        report(pd.read_csv(args.source, float_precision="round_trip"), args.out)
    else:
        run(args.source, args.out, args.repeat)
