"""Explain fixed D8500 winner gains via conditional contrasts, preserving every P1/P2 choice."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_value_phase import realized


def components(y, choice):
    """Columns are left+, left-, right+, right-. Zero is abstention."""
    if y.shape != (len(choice), 4) or not np.isin(choice, range(5)).all():
        raise ValueError("Expected four interventions and a valid winner")
    i = np.arange(len(choice))
    on = choice > 0
    k = np.maximum(choice - 1, 0)
    avg = y.mean(1)
    leg = y.reshape(-1, 2, 2).mean(2)[i, k // 2]
    sign = y.reshape(-1, 2, 2).mean(1)[i, k % 2]
    win = y[i, k]
    return {
        "uniform": avg,
        "gate": -avg * (~on),
        "leg": (leg - avg) * on,
        "direction": (win - leg) * on,
        "direction_first": (sign - avg) * on,
        "leg_last": (win - sign) * on,
        "selected": win * on,
    }


def read(folder, level):
    ref = pd.read_csv(folder / f"row{level}.csv")
    with np.load(folder / f"row{level}_150.npz") as z:
        keep = z["keep"]
        np.testing.assert_array_equal(z["ticks"][keep], ref.tick)
        np.testing.assert_array_equal(z["lanes"][keep] // 6, ref.trial)

        def get(prefix):
            r = realized(z[prefix + "reward"], z[prefix + "failed"]).reshape(32, 6, -1)[
                :, :, keep
            ]
            return (r[:, 1:5] - r[:, :1]).transpose(0, 2, 1)

        w, p = get("wm_"), get("")
    a = ref[["row", "kind", "trial", "tick", "choice"]].copy()
    c = ref.choice.to_numpy()
    np.testing.assert_array_equal(
        np.column_stack([np.zeros(len(c)), w.sum(0)]).argmax(1), c
    )
    for key, y, truth in [("w", w, ref.model), ("p", p, ref.physics)]:
        for start, end in [(0, 12), (12, 32), (0, 32)]:
            tag = {(0, 12): "pulse", (12, 32): "after", (0, 32): "full"}[start, end]
            gains = y[start:end].sum(0)
            v = components(gains, c)
            if tag == "full":
                np.testing.assert_allclose(v["selected"], truth, atol=1e-10)
            for name, b in v.items():
                a[f"{tag}_{key}_{name}"] = b
            for j in range(4):
                a[f"{tag}_{key}_{j}"] = gains[:, j]
    return a


def candidates(g, phase, source):
    return g[[f"{phase}_{source}_{j}" for j in range(4)]].to_numpy()


def scores(full, late, mode, alpha):
    if mode == "direction":
        late = late - late.reshape(-1, 2, 2).mean(2).repeat(2, axis=1)
    elif mode == "contrast":
        late = late - late.mean(1, keepdims=True)
    elif mode != "all":
        raise ValueError("Unknown mode")
    return full - (1 - alpha) * late


def reselect(d):
    for split, x in d.groupby("split"):
        for group, g in [("all", x), *x.groupby("kind")]:
            w = candidates(g, "full", "w")
            p = candidates(g, "full", "p")
            late = candidates(g, "after", "w")
            old = g.choice.to_numpy()
            for mode in ["direction", "contrast", "all"]:
                for alpha in (1.0, 0.75, 0.5, 0.0):
                    val = scores(w, late, mode, alpha)
                    for gate in ["original", "new"]:
                        on = old > 0 if gate == "original" else val.max(1) > 0
                        k = val.argmax(1)
                        y = p[np.arange(len(k)), k] * on
                        base = g.full_p_selected.to_numpy()
                        yield {
                            "split": split,
                            "group": group,
                            "mode": mode,
                            "alpha": alpha,
                            "gate": gate,
                            "active": on.sum(),
                            "changed": ((k + 1) * on != old).sum(),
                            "gain": y.mean(),
                            "negative": (y < -0.005).sum(),
                            "positive": (y > 0.005).sum(),
                            "improved": (y > base).sum(),
                            "worse": (y < base).sum(),
                        }


def summarize(d):
    for split, x in d.groupby("split"):
        for group, g in [("all", x), *x.groupby("kind")]:
            for phase in ["full", "pulse", "after"]:
                for name in [
                    "uniform",
                    "gate",
                    "leg",
                    "direction",
                    "direction_first",
                    "leg_last",
                    "selected",
                    "all_four",
                ]:
                    if name == "all_four":
                        u, v = candidates(g, phase, "w"), candidates(g, phase, "p")
                    else:
                        u, v = (g[f"{phase}_{k}_{name}"].to_numpy() for k in ["w", "p"])
                    err = (u - v).reshape(len(g), -1).mean(1)
                    route = (
                        pd.Series(err, index=g.index)
                        .groupby([g.row, g.kind, g.trial])
                        .agg(["sum", "size"])
                    )
                    loo = (err.sum() - route["sum"]) / (len(g) - route["size"])
                    yield {
                        "split": split,
                        "group": group,
                        "phase": phase,
                        "part": name,
                        "n": len(g),
                        "model": u.mean(),
                        "physics": v.mean(),
                        "bias": err.mean(),
                        "mae": abs(u - v).mean(),
                        "zero_mae": abs(v).mean(),
                        "drop_min": loo.min(),
                        "drop_max": loo.max(),
                        "routes": len(route),
                        "positive_routes": (route["sum"] > 0).sum(),
                    }


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    d = pd.concat(
        [
            read(root / sub / "branches", level).assign(split=split)
            for split, sub, levels in [
                ("P1", "", [1, 3, 5, 7, 9]),
                ("P2", "p2", [2, 4, 6, 8]),
            ]
            for level in levels
        ],
        ignore_index=True,
    )
    d.to_csv(
        out / "windows.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(reselect(d)).to_csv(
        out / "reselect.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(summarize(d)).to_csv(
        out / "summary.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
