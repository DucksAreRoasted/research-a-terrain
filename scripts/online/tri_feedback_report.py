"""P11 decompose pointwise action disagreement and score physical-input substitutions in feedback."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_feedback_collect import ARMS, FACTORS, PULSES
from scripts.online.tri_value_phase import realized


def allocation(errors):
    n = len(FACTORS)
    if errors.shape[-1] != 2**n:
        raise ValueError("Incomplete factorial")
    phi = []
    for j in range(n):
        bit = 1 << j
        phi.append(
            sum(
                (errors[..., k] - errors[..., k | bit])
                / (n * math.comb(n - 1, k.bit_count()))
                for k in range(1 << n)
                if not k & bit
            )
        )
    np.testing.assert_allclose(sum(phi), errors[..., 0] - errors[..., -1], atol=1e-10)
    return np.stack(phi, -1)


def routes(root, folder, level):
    with np.load(root / "branches" / f"row{level}_150.npz") as f:
        z = dict(f)
    with np.load(folder / f"physical_{level}.npz") as f:
        real = {k: f[k] for k in ("target", "feet", "failed", "reward", "contact")}
    ref = pd.read_csv(root / "branches" / f"row{level}.csv")
    n = len(z["keep"])
    b = np.flatnonzero(z["keep"])
    idx = (np.arange(5)[:, None] * n + b).T
    col = b + ref.choice.to_numpy() * n
    np.testing.assert_array_equal(ref.trial, z["lanes"][b] // 6)
    np.testing.assert_array_equal(ref.tick, z["ticks"][b])
    base = ref[["row", "kind", "tick", "trial", "choice"]].copy()
    delta = (real["target"] - z["target"])[:, idx]
    base["repeat_mse"] = (delta.astype(float) ** 2).mean((0, 2, 3))
    base["repeat_mm"] = 1000 * np.linalg.norm(
        real["feet"][-1, idx] - z["feet"][-1, idx], axis=-1
    ).mean((1, 2))
    base["repeat_contact"] = (real["contact"][:, idx] != z["contact"][:, idx]).mean(
        (0, 2, 3)
    )
    real_score = realized(real["reward"], real["failed"]).sum(0)
    base["gain"] = real_score[col] - real_score[b]
    base["repeat_gain"] = base.gain - ref.physics
    with np.load(folder / f"{level}_0.npz") as f:
        data = f["local"][:, idx].astype(float)
        base["center_mm"] = f["center_error"][:, idx].mean((0, 2)) * 1000
        for k in ("query_changed", "unknown"):
            base[k] = f[k][:, idx].mean((0, 2))
    point = []
    for label, block in [
        ("all", data),
        ("first8", data[:8]),
        ("last8", data[-8:]),
        ("untreated", data[:, :, :1]),
        ("chosen", data[:, np.arange(len(b)), ref.choice.to_numpy()][:, :, None, :]),
    ]:
        a = base.copy()
        errors = block.mean((0, 2))
        a["sample"] = label
        a[list(FACTORS)] = allocation(errors)
        for k in ARMS:
            a[f"mse{k}"] = errors[:, k]
        point.append(a)
    arms = []
    for k in (*ARMS, *PULSES):
        with np.load(folder / f"{level}_{k}.npz") as f:
            x = dict(f)
        m = base.copy()
        m["arm"] = k
        action = (x["target"][:, idx] - real["target"][:, idx]).astype(float)
        sq = (action**2).mean((2, 3))
        if k in PULSES:
            tag, bits = divmod(k, 1000)
            end = {1: 2, 2: 8, 3: 24}[tag]
            with np.load(folder / f"{level}_{bits if tag != 3 else 0}.npz") as f:
                np.testing.assert_array_equal(x["target"][:end], f["target"][:end])
        for j in (2, 3, 4, 8, 9, 12, 16, 24, 25, 32):
            m[f"step{j}"] = sq[j - 1]
        m["mse"] = sq.mean(0)
        m["last_mse"] = sq[-1]
        m["end"] = (x["failed"][:, idx] | real["failed"][:, idx]).any((0, 2))
        m["mm32"] = 1000 * np.linalg.norm(
            x["feet"][-1, idx] - real["feet"][-1, idx], axis=-1
        ).mean((1, 2))
        score = realized(x["reward"], x["failed"]).sum(0)
        diff = score - real_score
        m["bias"] = diff[col] - diff[b]
        m["mae"] = m.bias.abs()
        m["all_mae"] = np.abs(diff[idx[:, 1:]] - diff[b, None]).mean(1)
        win = idx[np.arange(len(b)), score[idx].argmax(1)]
        m["selected"] = real_score[win] - real_score[b]
        m["regret"] = real_score[idx].max(1) - real_score[win]
        m["harm"] = m.selected < 0
        if k == 0:
            np.testing.assert_array_equal(win, col)
            np.testing.assert_allclose(
                m.mse, point[0].mse0.to_numpy(), atol=2e-8, rtol=2e-4
            )
        if k == 127:
            assert m.mse.max() < 1e-11
        arms.append(m)
    return pd.concat(point, ignore_index=True), pd.concat(arms, ignore_index=True)


def groups(m):
    yield "all", m
    yield "hard", m[m.row >= 7]
    yield "stable", m[m.repeat_mse < 0.001**2]
    yield from m.groupby("kind")


def run(root, folder, out, levels):
    out.mkdir(exist_ok=True, parents=True)
    point, closed = [
        pd.concat(v, ignore_index=True)
        for v in zip(*(routes(root, folder, j) for j in levels), strict=True)
    ]
    local = []
    for sample, g in point.groupby("sample"):
        for group, h in groups(g):
            base = h.mse0.mean()
            row = {
                "sample": sample,
                "group": group,
                "n": len(h),
                "rms": np.sqrt(base),
                "repeat": np.sqrt(h.repeat_mse.mean()),
                **h[
                    [
                        "center_mm",
                        "query_changed",
                        "unknown",
                        "repeat_mm",
                        "repeat_contact",
                    ]
                ]
                .mean()
                .to_dict(),
            }
            row.update({k: h[k].mean() / base for k in FACTORS})
            row.update({f"reduce{k}": 1 - h[f"mse{k}"].mean() / base for k in ARMS})
            local.append(row)
    summary = []
    for group, g in groups(closed):
        zero = g[g.arm == 0].reset_index(drop=True)
        for k, h in g.groupby("arm"):
            h = h.reset_index(drop=True)
            assert (
                (
                    h[["row", "kind", "tick", "trial"]]
                    == zero[["row", "kind", "tick", "trial"]]
                )
                .all()
                .all()
            )
            change = zero.mse - h.mse
            byroute = change.groupby([h.row, h.kind, h.trial]).mean()
            bylayout = change.groupby([h.row, h.kind]).sum()
            denom = zero.mse.sum() - zero.mse.groupby([h.row, h.kind]).sum()
            loo = (change.sum() - bylayout) / denom
            summary.append(
                {
                    "group": group,
                    "arm": k,
                    "n": len(h),
                    "rms": np.sqrt(h.mse.mean()),
                    **{
                        f"step{j}": np.sqrt(h[f"step{j}"].mean())
                        for j in (2, 3, 4, 8, 9, 12, 16, 24, 25, 32)
                    },
                    "last_rms": np.sqrt(h.last_mse.mean()),
                    "reduction": change.sum() / zero.mse.sum(),
                    "route_better": (byroute > 0).sum(),
                    "routes": len(byroute),
                    "drop_min": loo.min(),
                    "drop_max": loo.max(),
                    **h[
                        [
                            "end",
                            "mm32",
                            "bias",
                            "mae",
                            "all_mae",
                            "selected",
                            "regret",
                            "harm",
                        ]
                    ]
                    .mean()
                    .to_dict(),
                }
            )
    for name, d in [("point", point), ("feedback", closed)]:
        d.to_csv(
            out / f"{name}.csv.gz",
            index=False,
            float_format="%.10g",
            compression={"method": "gzip", "mtime": 0},
        )
    for name, data in [("local", local), ("closed", summary)]:
        pd.DataFrame(data).to_csv(
            out / f"{name}.csv", index=False, float_format="%.10g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    args = p.parse_args()
    run(args.root, args.folder, args.out, args.rows)
