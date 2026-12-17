"""Measure two-step, same-action errors on unseen physical contacts."""

import numpy as np
import pandas as pd
import torch
from m71_data import OUT, STEPS, setup
from m71_eval import MODES, weights
from m71_train import dataset

from research_a.online.dynamics import new_model, predict, successor_residual
from research_a.robots.g1 import CONTROL_DT


@torch.no_grad()
def evaluate(
    step,
    *,
    directory=OUT,
    name="test",
    split="test",
    rows=None,
    seed=None,
    modes=MODES,
    load=weights,
):
    cp, _, env, geo, _s = setup(step, split, rows=rows, seed=seed)
    model = new_model(env.device, cp["config"]).eval()
    d = dataset(step, name, directory=directory)
    t, j, f = (d["strike"][:-2] & d["active"][2:, :, None]).nonzero().T
    i = t[:, None] + torch.arange(2, device=t.device)
    n = torch.arange(len(t), device=t.device)
    with np.load(directory / f"{name}_{step}.npz") as z:
        kinds = z["kinds"][j.cpu().numpy() % 18]
    rows = []
    for mode in modes:
        model.load_state_dict(load(step, cp, mode))
        fs, ms, path = [], [], []
        predict(
            model,
            geo,
            d["state"][t, j],
            d["target"][i, j[:, None]],
            d["previous"][t, j],
            forces=fs,
            moments=ms,
            trajectory=path,
        )
        delta = successor_residual(path, d["state"][i + 1, j[:, None]])[:, 1]
        pred = torch.cat([torch.stack(fs, 1), torch.stack(ms, 1)], -1) * CONTROL_DT
        diff = (pred - d["impulse"][i, j[:, None]]).sum(1)[n, f]
        rel = delta[:, 41:47] - delta[:, 47:53]
        vals = {
            "impulse": diff[:, :3].norm(dim=-1),
            "angular_impulse": diff[:, 3:].norm(dim=-1),
            "linear": delta[:, 6:9].norm(dim=-1),
            "angular": delta[:, 9:12].norm(dim=-1),
            "relative": rel.norm(dim=-1),
            "hip": rel[:, 0].abs(),
        }
        rows.append(
            pd.DataFrame(
                dict(
                    step=step,
                    mode=mode,
                    kind=kinds,
                    lane=j.cpu().numpy(),
                    tick=t.cpu().numpy(),
                    foot=f.cpu().numpy(),
                    **{k: v.cpu().numpy() for k, v in vals.items()},
                )
            )
        )
    return pd.concat(rows)


if __name__ == "__main__":
    d = pd.concat([evaluate(s) for s in STEPS])
    d.to_csv(OUT / "contact_errors.csv", index=False)
    print(d.groupby("mode").median(numeric_only=True).to_string())
