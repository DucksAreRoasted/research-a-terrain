"""Compare upside minus downside with fixed-action raw and risk-only scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_veto import (
    FEATURES,
    design,
    evaluate,
    mask,
    windows,
)
from scripts.online.tri_veto import (
    fit as fit_risk,
)
from scripts.online.tri_veto import (
    scores as risk_scores,
)


def positive_mean(a, y, penalty):
    """Log-link quasi-likelihood on nonnegative outcomes including zeros."""
    if not np.isfinite(y).all() or y.min() < 0 or y.mean() <= 0:
        raise ValueError("Expected nonnegative observations with positive mean")
    scale = float(y.mean())
    t = y / scale
    b = np.zeros(a.shape[1])

    def objective(u):
        eta = a @ u
        return np.exp(eta).sum() - t @ eta + 0.5 * u @ penalty @ u

    for _ in range(100):
        mu = np.exp(a @ b)
        grad = a.T @ (mu - t) + penalty @ b
        h = a.T @ (mu[:, None] * a) + penalty
        step = np.linalg.solve(h, grad)
        if np.max(abs(step)) < 1e-8:
            return {"coef": b.tolist(), "scale": scale}
        amount = 1.0
        while objective(b - amount * step) > objective(b) - 1e-4 * amount * (
            grad @ step
        ):
            amount *= 0.5
            if amount < 1e-10:
                raise ArithmeticError("Line search failed")
        b -= amount * step
    raise ArithmeticError("Fit did not converge")


def matrix(model, features):
    z = (design(features) - model["mean"]) / model["std"]
    return np.column_stack([np.ones(len(features)), z])


def fit(train):
    model = fit_risk(train)
    a = matrix(model, train[FEATURES])
    reg = np.diag([0.0] + [10.0] * len(FEATURES))
    y = train.physics.to_numpy()
    model["up"] = positive_mean(a, np.maximum(y, 0), reg)
    model["down"] = positive_mean(a, np.maximum(-y, 0), reg)
    model["direct"] = np.linalg.solve(a.T @ a + reg, a.T @ y).tolist()
    model["cutoff"] = {
        k: float(np.quantile(v, 0.25))
        for k, v in scores(model, train[FEATURES]).items()
    }
    return model


def predict(model, features):
    a = matrix(model, features)
    return tuple(
        model[k]["scale"] * np.exp(a @ model[k]["coef"]) for k in ["up", "down"]
    )


def scores(model, features):
    prior = risk_scores(model, features)
    up, down = predict(model, features)
    return {
        "raw": prior["raw"],
        "loss": prior["loss"],
        "direct": matrix(model, features) @ model["direct"],
        "up": up,
        "net": up - down,
    }


def robustness(d, split):
    """Re-rank within each terrain using the original count, then leave out one layout."""
    for rate in [90, 75, 50]:
        raw = d[f"keep_raw_{rate}"].to_numpy()
        for rule in ["net", "up", "direct", "loss"]:
            global_keep = d[f"keep_{rule}_{rate}"].to_numpy()
            local = np.zeros(len(d), bool)
            for _, x in d.groupby("kind"):
                local[x.index] = mask(x["score_" + rule].to_numpy(), raw[x.index].sum())
            for scope, keep in [("global", global_keep), ("terrain", local)]:
                if keep.sum() != raw.sum():
                    raise ValueError("Inconsistent budget")
                y = d.physics.to_numpy()
                diff = y * (keep.astype(int) - raw.astype(int))
                layout = (
                    pd.Series(diff, index=d.index)
                    .groupby([d.kind, d.row])
                    .agg(["sum", "size"])
                )
                drop = (diff.sum() - layout["sum"]) / (len(y) - layout["size"]).replace(
                    0, np.nan
                )
                yield {
                    "split": split,
                    "rate": rate,
                    "rule": rule,
                    "scope": scope,
                    "kept": keep.sum(),
                    "delta": diff.mean(),
                    "loss_delta": d.loss[keep].sum() - d.loss[raw].sum(),
                    "incoming": y[keep & ~raw].sum(),
                    "outgoing": y[raw & ~keep].sum(),
                    "swaps": (keep & ~raw).sum(),
                    "drop_min": drop.min(),
                    "drop_max": drop.max(),
                    "layouts": len(layout),
                    "positive": (layout["sum"] > 0).sum(),
                    "negative": (layout["sum"] < 0).sum(),
                }


def diagnostics(d, split):
    y = d.physics.to_numpy()
    for field, t in [
        ("up", np.maximum(y, 0)),
        ("down", np.maximum(-y, 0)),
        ("net", y),
        ("raw", y),
        ("direct", y),
    ]:
        v = d["score_" + field].to_numpy()
        yield {
            "split": split,
            "field": field,
            "forecast": v.mean(),
            "actual": t.mean(),
            "mae": abs(v - t).mean(),
            "rmse": np.sqrt(((v - t) ** 2).mean()),
            "max": v.max(),
        }


def run(evidence, out, new):
    out.mkdir(exist_ok=True, parents=True)
    train = windows(pd.read_csv(evidence / "tri_p2/train.csv.gz"))
    model = fit(train)
    (out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    rows = []
    diag = []
    checks = []
    frames = []
    for split, path in [
        ("P2", evidence / "tri_p2/test.csv.gz"),
        ("P16", evidence / "tri_p16/fresh.csv.gz"),
        ("P17", new),
    ]:
        if path is None:
            continue
        x = windows(pd.read_csv(path))
        rows.extend(evaluate(x, model, split, scorer=scores))
        x["score_down"] = predict(model, x[FEATURES])[1]
        checks.extend(robustness(x, split))
        diag.extend(diagnostics(x, split))
        frames.append(x.assign(split=split))
    pd.concat(frames, ignore_index=True).to_csv(
        out / "decisions.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    for name, data in [
        ("summary", rows),
        ("diagnostics", diag),
        ("robustness", checks),
    ]:
        pd.DataFrame(data).to_csv(
            out / f"{name}.csv", index=False, float_format="%.10g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--new", type=Path)
    args = p.parse_args()
    run(args.evidence, args.out, args.new)
