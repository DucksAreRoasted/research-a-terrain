"""How much information about next load time do current FPM coordinates add?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.online.tri_phase_report import prepare


def forecast(x, y, test, seed):
    # 60 = no complete event by 59. Ordered thresholds allow a median and P(T <= 27).
    torch.manual_seed(seed)
    mean = x.mean(0)
    scale = x.std(0).clip(min=0.01)

    def encode(a):
        return torch.as_tensor(((a - mean) / scale).clip(-6, 6), dtype=torch.float32)

    inputs = encode(x)
    labels = torch.tensor(y[:, None] <= np.arange(1, 60), dtype=torch.float32)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 59))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(15):
        for ids in torch.randperm(len(y)).split(512):
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(inputs[ids]), labels[ids]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        cdf = model(encode(test)).sigmoid().numpy()
    return 1 + (cdf < 0.5).sum(1), cdf[:, 26]


def timing(root, out):
    _, x, y, _ = prepare(root / "707.npz")
    meta, test, labels, _ = prepare(root / "808.npz")

    def first(data):
        t = data[64].landing_first.to_numpy()
        return np.where(t < 0, 60, t)

    train = first(y)
    expected = first(labels)
    rows = []
    for rule in ["constant", "phase", "phase_fpm", "phase_map", "all"]:
        for seed in [109, 110, 111]:
            if rule == "constant":
                pred = np.full(len(meta), np.median(train))
                prob = np.full(len(meta), (train <= 27).mean())
            else:
                pred, prob = forecast(x[rule], train, test[rule], seed)
            err = abs(pred - expected)
            for name, idx in [
                ("all", np.ones(len(meta), bool)),
                ("observed", expected < 60),
                ("risk", labels[32].risk_complete.to_numpy()),
            ]:
                rows.append(
                    {
                        "rule": rule,
                        "seed": seed,
                        "subset": name,
                        "n": idx.sum(),
                        "mae_ticks": err[idx].mean(),
                        "median_ticks": np.median(err[idx]),
                        "within2": (err[idx] <= 2).mean(),
                        "brier27": ((prob[idx] - (expected[idx] <= 27)) ** 2).mean(),
                    }
                )
    d = pd.DataFrame(rows)
    d.to_csv(out / "timing.csv", index=False, float_format="%.8f")
    print(
        d.groupby(["subset", "rule"])[["mae_ticks", "within2", "brier27"]]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    timing(args.root, args.out)
