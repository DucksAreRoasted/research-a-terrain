"""Cross-check the standalone teacher; paired intervals for score-maximizing choice."""

import numpy as np
import pandas as pd
from m716_eval import interval
from m717_eval import ROOT, feasible


def evaluate(d, choices):
    d = d.merge(
        choices, on=["seed", "lane", "start", "kind"], validate="one_to_one", how="left"
    )
    assert d["index"].notna().all()
    for seed, g in d.groupby("seed"):
        y = feasible(np.load(ROOT / f"traces_{seed}.npy")[:, 0, :, 1, :9])
        np.testing.assert_array_equal(
            y[np.arange(len(g)), g["index"].to_numpy()], g.full_argmax.to_numpy()
        )
    cols = ["base", "short_argmax", "pure_argmax", "full_argmax", "pulse", "best"]
    print("roots", len(d), "eligible", d.hybrid_auc.count(), d[cols].sum().to_dict())
    print(
        "distinct recovered episodes",
        d.query("full_argmax>base").groupby(["seed", "lane"]).ngroups,
    )
    print(d.groupby("kind")[cols].sum().round(2))
    print("auc", d[["prefix_auc", "wm_auc", "hybrid_auc"]].mean().to_numpy())
    for other in ["pulse", "pure_argmax", "short_argmax"]:
        print(other, interval(d, "full_argmax", other))
    return d


if __name__ == "__main__":
    choices = pd.read_csv(ROOT / "teacher_choices.csv")
    for names in [["replicate"], ["confirm", "replicate"], ["early45"]]:
        df = pd.concat(
            [pd.read_csv(ROOT / f"{name}_audit.csv") for name in names],
            ignore_index=True,
        )
        out = evaluate(df, choices)
        out.to_csv(ROOT / ("_".join(names) + "_comparison.csv"), index=False)
