"""Paired held-out audit. Count each M7.11 root once, not each simulated particle."""

import numpy as np
import pandas as pd
from m716_data import EARLY, HARD
from m716_rank import DEV, ROOT, auc, dataset


def score(features, folder=ROOT):
    out = {"wm": features["single"][..., 0], "boot": features["ensemble"][..., 0]}
    for name in ["rank", "top"]:
        with np.load(folder / f"{name}.npz") as state:
            assert set(state["train"]) == set(DEV)
            out[name] = features[state["mode"].item()] @ state["weights"]
    return out


def evaluate(folder, seed):
    assert seed not in DEV
    x, y, t = dataset(folder, seed)
    pred = score(x)
    d = pd.read_csv(folder / f"roots_{seed}.csv")
    assert (d.seed == seed).all()
    label = y[:, 1]
    d["base"] = label[:, 0]
    d["uniform"] = label.mean(1)
    d["pulse"] = label[:, 1:].mean(1)
    d["best"] = label.max(1)
    d["true_effect"] = (y[:, 1, 1:] - y[:, 0, 1:]).mean(1)
    d["feature_ms"] = 1000 * t / len(y)
    for name, values in pred.items():
        assert np.isfinite(values).all()
        d[name + "_effect"] = (values[:, 1, 1:] - values[:, 0, 1:]).mean(1)
        v = values[:, 1]
        pick = v.argmax(1)
        d[name + "_pick"] = pick
        d[name] = label[np.arange(len(label)), pick]
        d[name + "_auc"] = auc(v, label)
        d[name + "_gap"] = v.max(1) - v[:, 0]
        d[name + "_expected"] = ((v == v.max(1, keepdims=True)) * label).sum(1) / (
            v == v.max(1, keepdims=True)
        ).sum(1)
    return d


def interval(d, k, ref):
    # Resample complete lanes within each map; not uncertainty over new maps.
    rng = np.random.default_rng(716)
    parts = []
    for _, g in d.groupby("seed"):
        delta = (g[k] - g[ref]).groupby(g.lane).sum().to_numpy()
        parts.append(rng.choice(delta, size=(10000, len(delta))).sum(1))
    return np.quantile(np.sum(parts, axis=0), [0.025, 0.975])


def report(d, name):
    cols = ["base", "wm", "boot", "rank", "top", "uniform", "pulse", "best"]
    print(name, len(d), "sum", d[cols].sum().round(3).to_dict())
    print(d.groupby("seed")[cols].sum().round(2))
    print(d.groupby("kind")[cols].sum().round(2))
    print("eligible", d.top_auc.count())
    for k in ["wm", "boot", "rank", "top"]:
        diff = d[k] - d.base
        rel = d.true_effect * d[k + "_effect"]
        print(
            k,
            "auc",
            round(d[k + "_auc"].mean(), 4),
            "wins/losses",
            int((diff > 0).sum()),
            int((diff < 0).sum()),
            "prefix sign",
            (rel > 0).sum(),
            (rel < 0).sum(),
            ((d.true_effect != 0) & (rel == 0)).sum(),
            "CI vs uniform",
            interval(d, k, "uniform"),
        )
    print("feature ms", d.feature_ms.mean())


if __name__ == "__main__":
    import sys

    for name, seeds in [("hard", HARD), ("early", EARLY)]:
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        result = pd.concat([evaluate(ROOT, i) for i in seeds], ignore_index=True)
        result.to_csv(ROOT / f"{name}_results.csv", index=False)
        report(result, name)
