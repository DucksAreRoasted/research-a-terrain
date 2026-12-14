"""Fixed-action veto diagnostic. Risk heads use only P1 supervision and forecast inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["row", "kind", "trial", "tick"]
FEATURES = [
    "gain",
    "runner",
    "low",
    "mean",
    "early",
    "late",
    "advantage",
    "edge",
    "support",
    "base_edge",
    "base_support",
    "speed",
    "action_spread",
    "contact_spread",
    "foot_spread",
    "uncertain",
]
LABELS = ["all_loss", "loss"]


def windows(d):
    d = d.sort_values(KEY + ["pulse"]).reset_index(drop=True)
    if d.duplicated(KEY + ["pulse"]).any() or not d.groupby(KEY).size().eq(4).all():
        raise ValueError("Each fork requires four unique candidates")
    np.testing.assert_array_equal(d.pulse, np.tile([1, 2, 3, 4], len(d) // 4))

    def mat(k):
        return d[k].to_numpy(float).reshape(-1, 4)

    g = mat("gain")
    i = np.arange(len(g))
    k = g.argmax(1)

    def chosen(name):
        return mat(name)[i, k]

    x = d.iloc[::4][KEY].reset_index(drop=True)
    x["pulse"] = k + 1
    x["gain"] = chosen("gain")
    x["runner"] = np.sort(g, axis=1)[:, -2]
    x["low"] = g.min(1)
    x["mean"] = g.mean(1)
    x["early"] = chosen("gain16")
    x["late"] = x.gain - x.early
    x["advantage"] = x.gain - g[i, k ^ 1]
    x["edge"] = chosen("hiking_edge")
    x["base_edge"] = chosen("base_hiking_edge")
    for name in FEATURES[8:]:
        if name not in x:
            x[name] = chosen(name)
    x["physics"] = chosen("real")
    x["best"] = mat("real").max(1)
    x["loss"] = x.physics < -0.005
    x["all_loss"] = x.best < -0.005
    if not np.isfinite(x[FEATURES + ["physics", "best"]]).all().all():
        raise ValueError("Nonfinite data")
    return x[x.gain > 0].reset_index(drop=True)


def design(features):
    if list(features.columns) != FEATURES:
        raise ValueError("Forecast columns only")
    return np.arcsinh(features.to_numpy(float) / 0.01)


def fit(d):
    x = design(d[FEATURES])
    mean = x.mean(0)
    std = x.std(0).clip(min=1e-6)
    a = np.column_stack([np.ones(len(d)), (x - mean) / std])
    model = {"features": FEATURES, "mean": mean.tolist(), "std": std.tolist()}
    penalty = np.diag([0.0] + [10.0] * len(FEATURES))
    for label in LABELS:
        y = d[label].to_numpy(float)
        if len(np.unique(y)) < 2:
            raise ValueError("Both classes required")
        b = np.zeros(a.shape[1])
        for _ in range(60):
            prob = 1 / (1 + np.exp(-np.clip(a @ b, -35, 35)))
            grad = a.T @ (prob - y) + penalty @ b
            h = a.T @ ((prob * (1 - prob))[:, None] * a) + penalty
            step = np.linalg.solve(h, grad)
            b -= step
            if abs(step).max() < 1e-9:
                break
        else:
            raise ValueError("No convergence")
        model[label] = b.tolist()
    model["cutoff"] = {
        k: float(np.quantile(v, 0.25)) for k, v in scores(model, d[FEATURES]).items()
    }
    return model


def scores(model, features):
    if model["features"] != FEATURES:
        raise ValueError("Feature mismatch")
    a = (design(features) - model["mean"]) / model["std"]
    out = {"raw": features.gain.to_numpy()}
    for label in LABELS:
        b = np.asarray(model[label])
        out[label] = -(b[0] + a @ b[1:])
    return out


def mask(score, n):
    if not np.isfinite(score).all() or not 0 <= n <= len(score):
        raise ValueError("Invalid score or budget")
    result = np.zeros(len(score), bool)
    result[np.argsort(-score, kind="stable")[:n]] = True
    return result


def evaluate(d, model, split, *, scorer=scores):
    s = scorer(model, d[FEATURES])
    for name, v in s.items():
        d["score_" + name] = v
    for rate in [1.0, 0.9, 0.75, 0.5, None]:
        for name, v in s.items():
            if rate is None:
                keep = v >= model["cutoff"][name]
                tag = "frozen"
            else:
                keep = mask(v, round(rate * len(d)))
                tag = str(int(rate * 100))
            raw = mask(s["raw"], int(keep.sum()))
            d[f"keep_{name}_{tag}"] = keep
            for group, x in [("all", d), *d.groupby("kind")]:
                a = keep[x.index]
                b = raw[x.index]
                y = x.physics.to_numpy()
                net = y * (a.astype(int) - b.astype(int))
                route = (
                    pd.Series(net, index=x.index)
                    .groupby([x.row, x.kind, x.trial])
                    .sum()
                )
                leave = (net.sum() - route) / (
                    len(x) - x.groupby(["row", "kind", "trial"]).size()
                ).replace(0, np.nan)
                yield {
                    "split": split,
                    "group": group,
                    "rule": name,
                    "rate": rate if rate is not None else "frozen",
                    "raw_gain": y[b].sum() / len(x),
                    "all_total": x.all_loss.sum(),
                    "n": len(x),
                    "kept": a.sum(),
                    "gain": y[a].sum() / len(x),
                    "loss_kept": x.loss[a].sum(),
                    "all_caught": x.all_loss[~a].sum(),
                    "loss_caught": x.loss[~a].sum(),
                    "positive_dropped": (y[~a] > 0.005).sum(),
                    "high_dropped": (y[~a] > 0.02).sum(),
                    "missed_gain": np.maximum(y[~a], 0).sum(),
                    "avoided_loss": -np.minimum(y[~a], 0).sum(),
                    "swaps_in": (a & ~b).sum(),
                    "delta": net.mean(),
                    "drop_min": leave.min(),
                    "drop_max": leave.max(),
                    "routes_up": (route > 0).sum(),
                    "routes_down": (route < 0).sum(),
                }


def run(tables, fresh, out):
    out.mkdir(exist_ok=True, parents=True)
    train = windows(pd.read_csv(tables / "train.csv.gz"))
    model = fit(train)
    (out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    rows = []
    frames = []
    for split, path in [("P2", tables / "test.csv.gz"), ("fresh", fresh)]:
        if path is None:
            continue
        x = windows(pd.read_csv(path))
        rows.extend(evaluate(x, model, split))
        frames.append(x.assign(split=split))
    pd.concat(frames, ignore_index=True).to_csv(
        out / "decisions.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fresh", type=Path)
    args = p.parse_args()
    run(args.tables, args.fresh, args.out)
