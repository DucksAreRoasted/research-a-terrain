"""At the pulse midpoint, project the model Jacobian on a held-out MuJoCo secant."""

import gc

import pandas as pd
import torch
from m78_data import ROOT, STEPS, setup
from m78_train import data, difference, forecast, new_model, truth


def projections(model, geo, b):
    mid = (
        b["target"]
        .mean(1, keepdim=True)
        .expand_as(b["target"])
        .clone()
        .requires_grad_(True)
    )
    direction = difference(b["target"])
    y = forecast(model, geo, {**b, "target": mid})
    for k, actual in truth(b).items():
        response = difference(actual)
        for tick in [0, 1, 3, None] if k == "transfer" else [None]:
            label = response.clone()
            if tick is not None:
                label[:, torch.arange(4, device=label.device) != tick] = 0
            (g,) = torch.autograd.grad(
                (y[k][:, 0] * label).sum(), mid, retain_graph=True
            )
            dot = (g[:, 0] * direction).flatten(1).sum(1)
            assert torch.isfinite(dot).all()
            yield k, tick, label.flatten(1).norm(dim=1), dot


def check(step):
    cp, _, env, geo, _ = setup(step, "test", rows=[5, 12, 18], seed=714)
    b, kinds, _ = data(step, "holdout", env)
    model = new_model("cuda", cp["config"]).eval().requires_grad_(False)
    frames = []
    for mode in ("original", "absolute", "paired", "anchor"):
        model.load_state_dict(
            cp["model"]
            if mode == "original"
            else torch.load(
                ROOT / f"{mode}_{step}.pt", weights_only=True, map_location="cuda"
            )
        )
        for key, tick, magnitude, dot in projections(model, geo, b):
            frames.append(
                pd.DataFrame(
                    {
                        "step": step,
                        "mode": mode,
                        "kind": kinds,
                        "key": key,
                        "ms": 0 if tick is None else 20 * (tick + 1),
                        "norm": magnitude.cpu().numpy(),
                        "dot": dot.cpu().numpy(),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    frames = []
    for step in STEPS:
        frames.append(check(step))
        gc.collect()
        torch.cuda.empty_cache()
    x = pd.concat(frames, ignore_index=True)
    x["correct"] = x["dot"] > 0
    x.to_csv(ROOT / "gradient.csv", index=False)
    print(
        x.query("ms==0 and norm>1e-6").groupby(["key", "mode"]).correct.mean().unstack()
    )
    print(
        x.query("ms>0 and norm>.01")
        .groupby(["ms", "mode"])
        .correct.agg(["mean", "size"])
    )
    print(
        x.query("ms==80 and norm>.01")
        .groupby(["kind", "mode"])
        .correct.mean()
        .unstack()
    )
