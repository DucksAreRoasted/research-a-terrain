"""Pair all selectors on the same nine measured continuations at each root."""

import numpy as np
import pandas as pd
import torch
from m714_report import feasible
from m716_rank import auc
from m718_route import load as old_model
from m719_train import PRIOR, ROOT, TEST, load, samples


@torch.no_grad()
def audit():
    old, margin = old_model()
    model = load()
    rows = []
    for _, _, seed in TEST:
        d = pd.read_csv(PRIOR / f"roots_{seed}.csv")
        x, _ = samples(seed, PRIOR)
        a = old(x[:, :377])
        action18 = a[:, 1:].argmax(1) + 1
        trigger18 = a.amax(1) - a[:, 0] > margin
        b = model.direction(x)
        action19 = b.argmax(1) + 1
        trigger19 = model.gate(x).flatten() > model.threshold
        y = feasible(np.load(PRIOR / f"traces_{seed}.npy")[:, 0, :, 1, :9])
        d["base"] = y[:, 0].astype(int)
        d["best"] = y.any(1).astype(int)
        d["random"] = y[:, 1:].mean(1)
        d["auc18"] = auc(a[:, 1:].cpu().numpy(), y[:, 1:])
        d["auc19"] = auc(b.cpu().numpy(), y[:, 1:])
        d["history_gate"] = trigger19.cpu().numpy()
        choices = {
            "m718": trigger18 * action18,
            "m719": trigger19 * action19,
            "gate19_dir18": trigger19 * action18,
            "gate18_dir19": trigger18 * action19,
            "direction_only": action19,
        }
        for key, pick in choices.items():
            d[key + "_pick"] = pick.cpu().numpy()
            d[key] = y[np.arange(len(d)), pick.cpu().numpy()].astype(int)
        np.testing.assert_array_equal(model(x).argmax(1).cpu().numpy(), d.m719_pick)
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    saved = pd.read_csv(PRIOR / "windows.csv")
    np.testing.assert_array_equal(
        df[["seed", "lane", "start", "base", "m718_pick", "m718"]].to_numpy(),
        saved[["seed", "lane", "start", "base", "gated_pick", "gated"]].to_numpy(),
    )
    df["teacher"] = saved.teacher
    df.to_csv(ROOT / "windows.csv", index=False)
    cols = [
        "base",
        "m718",
        "m719",
        "gate19_dir18",
        "gate18_dir19",
        "direction_only",
        "teacher",
        "best",
        "random",
    ]
    print(df.groupby(["split", "kind"])[cols].sum().round(2).to_string())
    print(df.groupby("split")[cols].sum().round(2).to_string())
    for name, d in df.groupby("split"):
        print(
            name, len(d), "AUC", d[["auc18", "auc19"]].mean().to_list(), d.auc19.count()
        )
        for key in ("m718", "m719"):
            active = d[key + "_pick"] != 0
            print(
                key,
                "triggers",
                active.sum(),
                "false",
                (active & d.base.eq(1)).sum(),
                "saved",
                d[key].gt(d.base).sum(),
                "lost",
                d[key].lt(d.base).sum(),
            )
        print(d.groupby("seed")[["base", "m718", "m719", "teacher", "best"]].sum())


if __name__ == "__main__":
    audit()
