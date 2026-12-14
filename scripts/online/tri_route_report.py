"""Audit P0 pairing and P1 branch completeness before summarizing."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research_a.models.rollout import unpack
from research_a.online.dynamics import FlatGeometry
from research_a.online.env import flat_model
from scripts.online.tri_branches import TICKS
from scripts.online.tri_factor import MODES, SHA
from scripts.online.tri_summary import KINDS

KEYS = ["row", "kind", "trial"]


def factor_effects(x):
    # All effects are live minus fixed. The two averaged effects add to normal - nominal.
    a = x.normal - x.coord
    b = x["query"] - x.nominal
    c = x.normal - x["query"]
    d = x.coord - x.nominal
    return pd.DataFrame(
        {
            "coord_live": a,
            "coord_fixed": b,
            "query_live": c,
            "query_fixed": d,
            "coordinate": (a + b) / 2,
            "window": (c + d) / 2,
            "interaction": a - b,
        }
    )


def continuation(root, rows):
    """Cross-check the unperturbed simulation against the archived route, before divergence."""
    geo = FlatGeometry(flat_model(), torch.device("cpu"))
    records = []
    for row in rows:
        with np.load(root / f"factor/row{row}.npz") as f:
            states, targets, active = f["state"], f["target"], f["active"]
        for path in sorted((root / "branches").glob(f"row{row}_*.npz")):
            with np.load(path) as z:
                tick, lane = z["ticks"], z["lanes"]
                idx = np.flatnonzero(z["keep"])
                feet = z["feet"]
                goal = z["target"]
                for h in (1, 8, 32):
                    t = tick + h
                    ref = geo.feet(unpack(torch.from_numpy(states[t, lane])))[0].numpy()
                    mm = (
                        np.linalg.norm(ref - feet[h - 1, : len(lane)], axis=-1).mean(1)
                        * 1000
                    )
                    diff = abs(targets[t - 1, lane] - goal[h - 1, : len(lane)]).max(1)
                    for j in idx:
                        if active[t[j] - 1, lane[j]]:
                            records.append(
                                {
                                    "row": row,
                                    "kind": KINDS[lane[j] % 6],
                                    "trial": lane[j] // 6,
                                    "tick": tick[j],
                                    "h": h,
                                    "mm": mm[j],
                                    "rad": diff[j],
                                }
                            )
    table = pd.DataFrame(records)
    if (
        table.duplicated(KEYS + ["tick", "h"]).any()
        or table[table.h == 1].rad.max() > 2e-5
    ):
        raise ValueError("Inconsistent replay")
    return table


def audit(root, rows):
    meta = json.loads((root / "factor/protocol.json").read_text())
    if meta["sha256"] != SHA or meta["repeats"] != 4:
        raise ValueError("Expected D8500, four trials")

    def read(folder):
        return pd.concat(
            [pd.read_csv(root / folder / f"row{r}.csv") for r in rows],
            ignore_index=True,
        ).copy()

    f, i, b = map(read, ["factor", "instant", "branches"])
    idx = pd.MultiIndex.from_product([rows, KINDS, range(4)], names=KEYS)

    def check(data, columns, index):
        actual = data.set_index(columns)
        if not actual.index.is_unique or not actual.index.sort_values().equals(
            index.sort_values()
        ):
            raise ValueError("Unpaired records")
        if not np.isfinite(actual.to_numpy(dtype=float)).all():
            raise ValueError("Invalid records")

    check(
        f, KEYS + ["mode"], pd.MultiIndex.from_product([rows, KINDS, range(4), MODES])
    )
    check(i, KEYS, idx)
    expected = []
    for row in rows:
        with np.load(root / f"factor/row{row}.npz") as src:
            live = src["active"]
            if np.any(live[1:] & ~live[:-1]):
                raise ValueError("Unexpected reset")
            for tick in TICKS:
                expected.extend(
                    (row, KINDS[j % 6], j // 6, tick)
                    for j in np.flatnonzero(live[tick])
                )
    check(b, KEYS + ["tick"], pd.MultiIndex.from_tuples(expected))
    np.testing.assert_allclose(b.bias, b.model - b.physics, atol=1e-7)
    np.testing.assert_allclose(b.bias, b.policy32 + b.contact32 + b.rest32, atol=1e-7)
    np.testing.assert_allclose(b.model, b.search_pred4, atol=1e-7)
    np.testing.assert_allclose(b.physics, b.search_real4, atol=1e-7)
    for k in (
        "support",
        "hiking_edge",
        "slip",
        "impact",
        "speed",
        "turn",
        "gait",
        "clearance",
        "standing",
        "posture_and_other_motion",
        "action_change",
    ):
        b["err_" + k] = b["wm_" + k] - b["sim_" + k]
    np.testing.assert_allclose(b.bias, b.filter(regex="^err_").sum(axis=1), atol=2e-6)
    b["geometry"] = b.err_support + b.err_hiking_edge
    b["forced_geometry"] = (
        b.forced_support + b.forced_hiking_edge - b.sim_support - b.sim_hiking_edge
    )
    b["gap_abs"] = b.bias.abs()
    b["contact_abs"] = b.contact32.abs()
    b["both_live"] = (b.ends == 0) & (b.forced_ends == 0)
    return f, i, b


def summarize(f, i, b, out):
    out.mkdir(exist_ok=True, parents=True)

    def export(df, name):
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.9f")

    x = f.pivot(index=KEYS, columns="mode", values="passed")[list(MODES)]
    pairs = x.join(factor_effects(x)).reset_index()
    export(pairs, "pairs")
    export(f, "routes")
    export(i, "instant")
    export(b, "branches")
    cases = []
    for label, g in [("all", pairs), *pairs.groupby("kind"), *pairs.groupby("row")]:
        cases.append(
            {"group": label, "n": len(g), **g.drop(columns=KEYS).sum().to_dict()}
        )
    export(pd.DataFrame(cases), "effects")
    cols = [
        "model",
        "physics",
        "bias",
        "gap_abs",
        "oracle",
        "matched",
        "fixed",
        "base_error",
        "winner_error",
        "policy32",
        "contact32",
        "contact_abs",
        "rest32",
        "geometry",
        "forced_geometry",
        "mm32",
        "forced_mm32",
        "base_failed",
        "winner_failed",
        "base_pred_failed",
        "winner_pred_failed",
    ]
    cols += list(b.filter(regex="^(err_|omit_|search_|short|w[0-9]|r[0-9])"))
    summary = []

    def add(scope, d):
        if not len(d):
            return
        summary.append(
            {
                "group": scope,
                "n": len(d),
                "choices": (d.choice != 0).sum(),
                "help": (d.physics > 0.005).sum(),
                "harm": (d.physics < -0.005).sum(),
                "median": d.bias.median(),
                "sham95": d.sham.abs().quantile(0.95),
                "ends_n": d.ends.sum(),
                "route_mean": d.groupby(KEYS).bias.mean().mean(),
                **d[cols].mean().to_dict(),
            }
        )

    add("all", b)
    for field in ("kind", "row", "tick"):
        for name, g in b.groupby(field):
            add(f"{field}_{name}", g)
    for name, g in [
        ("low", b[b.row <= 5]),
        ("high", b[b.row >= 7]),
        ("survive", b[b.both_live]),
        ("normal_edge", b[b.base_edge_cost > 0]),
        ("normal_no_edge", b[b.base_edge_cost == 0]),
        ("intervened", b[b.choice != 0]),
        ("forecast_ge_005", b[b.model >= 0.05]),
        ("forecast_lt_005", b[b.model < 0.05]),
        (
            "trim_1pct_each_tail",
            b[b.bias.between(b.bias.quantile(0.01), b.bias.quantile(0.99))],
        ),
    ]:
        add(name, g)
    for r in b.row.unique():
        add(f"without_{r}", b[b.row != r])
    for k in KINDS:
        add("without_" + k, b[b.kind != k])
    export(pd.DataFrame(summary), "gains")
    print(pd.DataFrame(cases).to_string(index=False))
    print(pd.DataFrame(summary).iloc[:12, :18].round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    args = p.parse_args()
    tables = audit(args.root, args.rows)
    cal = continuation(args.root, args.rows)
    assert len(cal[cal.h == 1]) == len(tables[-1])
    summarize(*tables, args.out)
    cal.to_csv(args.out / "continuation.csv", index=False, float_format="%.9f")
