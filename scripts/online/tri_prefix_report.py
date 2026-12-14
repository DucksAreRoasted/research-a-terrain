"""P10: compare fixed winners under replay, policy feedback and three-phase action swaps."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_prefix_collect import controls, schedules
from scripts.online.tri_value_phase import onset, parts, realized


def attribution(values):
    # Three-factor Shapley decomposition of the reduction in each paired metric.
    terms = []
    for bit in (1, 2, 4):
        terms.append(
            sum(
                (values[i] - values[i | bit]) / (6 if i.bit_count() == 1 else 3)
                for i in range(8)
                if not i & bit
            )
        )
    np.testing.assert_allclose(sum(terms), values[0] - values[7], atol=1e-8)
    return terms


def paired(trace, base, pick):
    return trace[:, pick] - trace[:, base]


def collect(root, level):
    with np.load(root / "branches" / f"row{level}_150.npz") as f:
        z = dict(f)
    ref = pd.read_csv(root / "branches" / f"row{level}.csv")
    n = len(z["keep"])
    b = np.flatnonzero(z["keep"])
    p = b + n * ref.choice.to_numpy()
    first = onset(z["loaded"][:, :n], z["failed"][:, :n], 1)
    masks = parts(z["reward"][:, b], first[b])
    truth = realized(z["reward"], z["failed"])
    real = paired(truth, b, p)
    np.testing.assert_allclose(real.sum(0), ref.physics, atol=1e-7)
    frames = []
    with np.load(root / "p10" / f"{level}_mix7.npz") as f:
        full = dict(f)
    for arm, rule, live in [*schedules(first), *controls(first, z)]:
        with np.load(root / "p10" / f"{level}_{arm}.npz") as f:
            x = dict(f)
        if live:
            forced = np.tile(rule, (1, 6))
            for k in ("feet", "contact", "reward", "failed", "target_rms"):
                np.testing.assert_array_equal(x[k][forced], full[k][forced])
        m = ref[["row", "kind", "tick", "trial", "choice", "physics"]].copy()
        m["arm"] = arm
        m["hit"] = first[b]
        m["replaced"] = rule[:, b].sum(0)
        pred = realized(x["reward"], x["failed"])
        scores = pred.sum(0).reshape(6, n)[:5, b]
        realized_scores = truth.sum(0).reshape(6, n)[:5, b]
        winner = scores.argmax(0)
        ix = np.arange(len(b))
        m["picked_gain"] = realized_scores[winner, ix] - realized_scores[0]
        m["regret"] = realized_scores.max(0) - realized_scores[winner, ix]
        m["harm"] = m.picked_gain < 0
        m["same"] = winner == ref.choice
        m["correct"] = winner == realized_scores.argmax(0)
        if arm in ("live0", "mix0"):
            np.testing.assert_array_equal(winner, ref.choice)
        diff = pred - truth
        delta = paired(diff, b, p)
        m["bias"] = delta.sum(0)
        m["mae"] = abs(m.bias)
        m["fixed_bias"] = diff.sum(0).reshape(6, n)[1:5, b].mean(0) - diff.sum(0)[b]
        m["all_mae"] = abs(diff.sum(0).reshape(6, n)[1:5, b] - diff.sum(0)[b]).mean(0)
        m["step_abs"] = abs(delta).sum(0)
        m["end"] = (
            x["failed"][:, p].any(0)
            | x["failed"][:, b].any(0)
            | z["failed"][:, p].any(0)
            | z["failed"][:, b].any(0)
        )
        for k, mask in masks.items():
            m["hit_step" if k == "impact" else k] = (mask * delta).sum(0)
        for k in ("support", "hiking_edge", "slip", "action_change", "impact"):
            e = realized(x[k], x["failed"]) - realized(z["real_" + k], z["failed"])
            m[k] = paired(e, b, p).sum(0)
            m[k + "_mae"] = m[k].abs()
            m[k + "_abs"] = abs(e[:, p]).sum(0)
        np.testing.assert_allclose(
            m[["before", "hit_step", "next5", "later", "none"]].sum(axis=1),
            m.bias,
            atol=1e-9,
        )
        m["no_change_cost"] = m.bias - m.action_change
        m["no_change_mae"] = abs(m.no_change_cost)
        distance = (
            np.linalg.norm(x["feet"][:, p] - z["feet"][:, p], axis=-1).mean(-1) * 1000
        )
        m["contact_mae"] = abs(x["contact"][:, p] - z["contact"][:, p]).mean((0, 2))
        m["target_rms"] = np.sqrt((x["target_rms"][:, p] ** 2).mean(0))
        m["last_target"] = x["target_rms"][-1, p]
        for j in [8, 16, 24, 32]:
            m[f"mm{j}"] = distance[j - 1]
        if arm in ("mix0", "live0", "mix7"):
            baseline = arm != "mix7"
            target = ref.bias if baseline else ref.bias - ref.policy32
            np.testing.assert_allclose(m.bias, target, atol=2e-5)
            np.testing.assert_allclose(
                m.mm32, ref.mm32 if baseline else ref.forced_mm32, atol=2e-3
            )
            for k in ("support", "hiking_edge", "slip", "action_change", "impact"):
                np.testing.assert_allclose(
                    m[k],
                    ref[("wm_" if baseline else "forced_") + k] - ref["sim_" + k],
                    atol=2e-5,
                )
        frames.append(m)
    by_arm = {m.arm.iloc[0]: m for m in frames}
    control = by_arm["live_five"].copy()
    control["arm"] = "other_time"
    count = ref.groupby(["kind", "tick"]).tick.transform("size").to_numpy()
    cols = control.columns[control.columns.get_loc("replaced") :]
    data = np.stack(
        [by_arm[f"rotate{j}"][cols].to_numpy(dtype=float) for j in (1, 2, 3)]
    )
    weight = np.arange(3)[:, None] < np.maximum(1, count - 1)
    avg = (data * weight[..., None]).sum(0) / weight.sum(0)[:, None]
    control = pd.concat(
        [
            control.iloc[:, : control.columns.get_loc("replaced")],
            pd.DataFrame(avg, columns=cols),
        ],
        axis=1,
    )
    for _, g in control.groupby(["kind", "tick"]):
        np.testing.assert_allclose(
            g.replaced.sum(), by_arm["live_five"].loc[g.index, "replaced"].sum()
        )
    return pd.concat([*frames, control], ignore_index=True)


def groups(df):
    yield "all", df
    yield "hard", df[df.row >= 7]
    yield "active", df[df.choice != 0]
    yield "early_hit", df[df.hit < 16]
    yield "late_hit", df[(df.hit >= 16) & (df.hit < 32)]
    yield from df.groupby("kind")


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    df = pd.concat([collect(root, j) for j in (1, 3, 5, 7, 9)], ignore_index=True)
    # other_time stores fractions, so export ordinary boolean observations as 0/1 too.
    for field in ("end", "harm", "same", "correct"):
        df[field] = df[field].astype(float)
    df.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    cols = list(df.columns[df.columns.get_loc("replaced") :])
    summary = []
    splits = []
    checks = []
    keys = ["row", "kind", "tick", "trial"]
    for label, g in groups(df):
        batches = {k: m.set_index(keys).sort_index() for k, m in g.groupby("arm")}
        base = batches["mix0"]
        for k, m in batches.items():
            assert m.index.equals(base.index)
            summary.append(
                {"group": label, "arm": k, "n": len(m), **m[cols].mean().to_dict()}
            )
            for field in ("bias", "mae", "mm32", "support_abs", "hiking_edge_abs"):
                delta = base[field] - m[field]
                route = delta.groupby(level=["row", "kind", "trial"]).mean()
                layout = delta.groupby(level=["row", "kind"]).agg(["sum", "size"])
                loo = (delta.sum() - layout["sum"]) / (len(delta) - layout["size"])
                checks.append(
                    {
                        "group": label,
                        "arm": k,
                        "metric": field,
                        "reduction": delta.mean(),
                        "median": delta.median(),
                        "routes": len(route),
                        "route_mean": route.mean(),
                        "positive_routes": (route > 0).sum(),
                        "drop_min": loo.min(),
                        "drop_max": loo.max(),
                    }
                )
        metrics = [
            "bias",
            "mae",
            "all_mae",
            "step_abs",
            "before",
            "hit_step",
            "next5",
            "later",
            "none",
            "support",
            "hiking_edge",
            "slip",
            "no_change_cost",
            "no_change_mae",
            "mm32",
            "support_abs",
            "hiking_edge_abs",
        ]
        contributions = attribution(
            [batches[f"mix{i}"][metrics].to_numpy(dtype=float) for i in range(8)]
        )
        for phase, x in zip(
            ["through_hit", "next5", "later"], contributions, strict=True
        ):
            splits.append(
                {
                    "group": label,
                    "phase": phase,
                    **dict(zip(metrics, x.mean(0), strict=True)),
                }
            )
    timing = []
    for label, g in groups(df):
        x = g[g.arm == "live_five"].set_index(keys)
        y = g[g.arm == "other_time"].set_index(keys)
        for k in ["mae", "all_mae", "mm32", "regret", "support_abs", "hiking_edge_abs"]:
            delta = y[k] - x[k]
            q = delta.groupby(level=["row", "kind"]).agg(["size", "sum"])
            loo = (delta.sum() - q["sum"]) / (len(delta) - q["size"])
            timing.append(
                {
                    "group": label,
                    "metric": k,
                    "n": len(x),
                    "other": y[k].mean(),
                    "aligned": x[k].mean(),
                    "reduction": delta.mean(),
                    "drop_min": loo.min(),
                    "drop_max": loo.max(),
                }
            )
    pd.DataFrame(timing).to_csv(out / "timing.csv", index=False, float_format="%.10g")
    for name, items in [
        ("summary", summary),
        ("attribution", splits),
        ("sensitivity", checks),
    ]:
        pd.DataFrame(items).to_csv(
            out / f"{name}.csv", index=False, float_format="%.10g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
