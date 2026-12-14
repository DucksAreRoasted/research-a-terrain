"""P27 paired horizon estimates, retaining all six branch records for audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_bilateral import measure

KEY = ["split", "trial", "tile"]
COLUMNS = ["single", "r32", "r48", "r64"]


def extract(root, split):
    meta = json.loads((root / f"{split}.json").read_text())
    keep = np.asarray(meta["eligible"], bool)
    n = len(keep)
    front = np.tile(np.asarray(meta["templates"])[:, 0], n)
    with np.load(root / f"{split}_0.npz") as first:
        if any(
            first[k].shape != (64, 6 * n)
            for k in first.files
            if k.endswith(("_reward", "_failed"))
        ):
            raise ValueError("Expected 64 steps per forecast")
        scores = {}
        for h in (32, 48, 64):
            bank = []
            for origin in ("wm", "p10", "p20", "p30"):
                v = returns(
                    first[origin + "_reward"][:h], first[origin + "_failed"][:h]
                )
                bank.append(v - np.tile(v[:n], 6))
            scores[f"r{h}"] = np.mean(bank, axis=0)
            if h == 32:
                scores["single"] = bank[0]
        expected = first["wm_reward"][:32], first["wm_failed"][:32]
    for repeat in (0, 1):
        with np.load(root / f"{split}_{repeat}.npz") as z:
            np.testing.assert_allclose(
                z["wm_reward"][:32], expected[0], atol=2e-5, rtol=0
            )
            np.testing.assert_array_equal(z["wm_failed"][:32], expected[1])
            done = z["failed"]
            if done.shape != (192, 6 * n):
                raise ValueError("Missing physical branches")
            d = measure(z["load"], z["slip"], done, z["upright"])
            d["passed"] = (~done.any(0)) & (z["x"][-1] >= front + 0.5)
            d["survived"] = ~done.any(0)
            reward = z["reward"]
            for h in (32, 48, 64, 192):
                r = returns(reward[:h], done[:h])
                d[f"gain{h}"] = r - np.tile(r[:n], 6)
        d = d.assign(
            split=split,
            trial=d.index % n // 6,
            tile=d.index % 6,
            pulse=d.index // n,
            run=repeat,
            **scores,
        )
        yield d[np.tile(keep, 6)]


def choose(scores):
    if list(scores.columns) != COLUMNS or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Predictions only")
    a = scores.to_numpy().reshape(-1, 6, len(COLUMNS))
    ids = {k: a[:, :5, j].argmax(1) for j, k in enumerate(COLUMNS)}
    ids["none"] = np.zeros(len(a), int)
    ids["sham"] = np.full(len(a), 5, int)
    return ids


def stats(a, b):
    if not a[KEY].equals(b[KEY]):
        raise ValueError("Unpaired cases")
    for group, index in [
        ("all", a.index),
        *a.groupby("split").groups.items(),
        *[
            (f"{s}{k}", idx)
            for (s, k), idx in a.groupby(["split", "tile"]).groups.items()
        ],
    ]:
        x, y = a.loc[index], b.loc[index]
        row = {
            "group": group,
            "n": len(x),
            "changed": (x.pulse != y.pulse).sum(),
            "passed": y.passed.sum(),
            "base_pass": x.passed.sum(),
            "gained": (y.passed & ~x.passed).sum(),
            "lost": (x.passed & ~y.passed).sum(),
        }
        both = x.passed & y.passed
        delta = (y.fixed192 - x.fixed192)[both].dropna()
        row.update(
            passed_pairs=len(delta),
            passed_delta=delta.mean(),
            less=(delta < 0).sum(),
            more=(delta > 0).sum(),
        )
        common = (
            x.fixed192.notna()
            & y.fixed192.notna()
            & x.total800.notna()
            & y.total800.notna()
        )
        full = (y.fixed192 - x.fixed192)[common]
        early = (y.total800 - x.total800)[common]
        row.update(
            common=common.sum(),
            full=full.mean(),
            early=early.mean(),
            outside=(full - early).mean(),
            speed_delta=(
                y.fixed192 / y.time192.replace(0, np.nan)
                - x.fixed192 / x.time192.replace(0, np.nan)
            )[common].mean(),
        )
        for k in [
            "fixed192",
            "time192",
            "total800",
            "peak800",
            "valid800",
            "post_mm",
            "gain32",
            "gain192",
            "survived",
        ]:
            diff = y[k].astype(float) - x[k].astype(float)
            valid = diff.notna()
            row[k + "_pairs"] = valid.sum()
            row[k + "_base"] = x[k][valid].mean()
            row[k] = y[k][valid].mean()
            row[k + "_delta"] = diff.mean()
        yield row


def report(d):
    anchor = None
    for run, raw in d.groupby("run"):
        z = raw.sort_values(KEY + ["pulse"]).reset_index(drop=True)
        if z.duplicated(KEY + ["pulse"]).any() or not z.groupby(KEY).size().eq(6).all():
            raise ValueError("Incomplete case")
        np.testing.assert_array_equal(z.pulse, np.tile(np.arange(6), len(z) // 6))
        check = z[KEY + ["pulse"] + COLUMNS]
        if anchor is None:
            anchor = check
        pd.testing.assert_frame_equal(check, anchor, check_exact=True)
        c = {
            k: z.iloc[6 * np.arange(len(ids)) + ids].reset_index(drop=True)
            for k, ids in choose(z[COLUMNS]).items()
        }
        for ref, candidate in [
            ("r32", "r48"),
            ("r32", "r64"),
            ("r48", "r64"),
            ("single", "r32"),
            ("single", "r48"),
            ("none", "r48"),
            ("none", "sham"),
        ]:
            for row in stats(c[ref], c[candidate]):
                yield {"run": run, "ref": ref, "policy": candidate, **row}


def calibration(d):
    for run, raw in d.groupby("run"):
        z = raw.sort_values(KEY + ["pulse"]).reset_index(drop=True)
        for name, ids in choose(z[COLUMNS]).items():
            if name not in COLUMNS:
                continue
            h = 32 if name == "single" else int(name[1:])
            x = z.iloc[6 * np.arange(len(ids)) + ids]
            for label, g in [("all", x), *x.groupby("split")]:
                for score in ["single", "r32"] if h == 32 else [name]:
                    pred = g[score]
                    y = g[f"gain{h}"]
                    delta = pred - y
                    yield {
                        "run": run,
                        "policy": name,
                        "group": label,
                        "scorer": score,
                        "n": len(g),
                        "predicted": pred.mean(),
                        "measured": y.mean(),
                        "bias": delta.mean(),
                        "mae": delta.abs().mean(),
                        "negative": (y < 0).sum(),
                        "act": (g.pulse != 0).sum(),
                    }


def run(source, out):
    out.mkdir(exist_ok=True, parents=True)
    if source.is_dir():
        chunks = []
        for split in ["C", "D"]:
            (out / f"{split}.json").write_bytes((source / f"{split}.json").read_bytes())
            chunks.extend(extract(source, split))
        source = out / "branches.csv.gz"
        pd.concat(chunks, ignore_index=True).to_csv(
            source,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    d = pd.read_csv(source, float_precision="round_trip")
    if set(d.run) != {0, 1} or set(d.split) != {"C", "D"}:
        raise ValueError("Both runs and splits required")
    pd.DataFrame(calibration(d)).to_csv(
        out / "calibration.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(report(d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
