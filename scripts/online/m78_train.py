"""Fixed-budget matched response supervision with independent evaluation tiles."""

import gc
import time

import mujoco as mj
import numpy as np
import pandas as pd
import torch
from m78_data import ROOT, STEPS, setup

from research_a.online.dynamics import new_model
from research_a.online.paired_response import (
    difference,
    features,
    forecast,
    objective,
    scales,
)


def data(step, split, env):
    with np.load(ROOT / f"{split}_{step}.npz") as z:
        raw = z["raw"]
        d = mj.MjData(env.model)
        mats = np.empty((len(raw), 3, 35))
        body = int(env.model.jnt_bodyid[0])
        for x, m in zip(raw, mats, strict=True):
            d.qpos[:] = x[:36]
            mj.mj_kinematics(env.model, d)
            mj.mj_comPos(env.model, d)
            mj.mj_angmomMat(env.model, d, m, body)
        assert np.isfinite(mats).all() and np.linalg.norm(mats) > 0
        b = {
            k: torch.tensor(z[k], device="cuda")
            for k in ("raw", "prev", "target", "vel", "impulse")
        }
        b["matrix"] = torch.tensor(mats, dtype=torch.float32, device="cuda")
        return b, z["kinds"][z["ids"][:, 1] % 6], z["seeds"]


def truth(b):
    return features(b["vel"], b["impulse"], b["matrix"])


@torch.no_grad()
def evaluate(model, geo, test, kinds, mode, step):
    result = []
    for k, p in forecast(model, geo, test).items():
        y = truth(test)[k]
        a, b = difference(p).flatten(1), difference(y).flatten(1)
        cos = torch.nn.functional.cosine_similarity(a, b)
        for kind in np.unique(kinds):
            sel = torch.tensor(kinds == kind, device="cuda")
            nonzero = sel & (b.norm(dim=1) > 1e-6)
            result.append(
                {
                    "step": step,
                    "kind": kind,
                    "mode": mode,
                    "key": k,
                    "diff_mse": (a[sel] - b[sel]).square().mean().item(),
                    "abs_mse": (p[sel] - y[sel]).square().mean().item(),
                    "sum_cos": cos[nonzero].sum().item(),
                    "n": nonzero.sum().item(),
                }
            )
    return result


def run(step, anchor=False):
    cp, _, e, geo, _ = setup(step, "train")
    train, _, seeds = data(step, "train", e)
    _, _, test_env, test_geo, _ = setup(step, "test")
    test, kinds, test_seeds = data(step, "test", test_env)
    assert not set(seeds) & set(test_seeds)
    assert "left" in e.joints.names[0] and "right" in e.joints.names[6]
    scale = scales(truth(train))
    model = new_model("cuda", cp["config"])
    model.load_state_dict(cp["model"])
    rows = evaluate(model.eval(), test_geo, test, kinds, "original", step)
    generator = torch.Generator(device="cuda").manual_seed(78 + step)
    ids = torch.randint(
        len(train["raw"]), (128, 96), device="cuda", generator=generator
    )
    if anchor:
        from research_a.online.paired_response import anchored

        with torch.no_grad():
            center = {k: x.mean(1) for k, x in forecast(model, geo, train).items()}
    for mode in ("anchor",) if anchor else ("absolute", "paired"):
        model.load_state_dict(cp["model"])
        model.train()
        opt = torch.optim.AdamW(
            model.parameters(), lr=3e-6, weight_decay=0.0, fused=True
        )
        log = []
        for idx in ids:
            torch.cuda.synchronize()
            start = time.perf_counter()
            b = {k: v[idx] for k, v in train.items()}
            opt.zero_grad(set_to_none=True)
            if anchor:
                loss = anchored(
                    forecast(model, geo, b),
                    truth(b),
                    scale,
                    {k: x[idx] for k, x in center.items()},
                )
            else:
                loss = objective(
                    forecast(model, geo, b), truth(b), scale, mode == "paired"
                )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            torch.cuda.synchronize()
            log.append((time.perf_counter() - start, loss.item(), norm.item()))
        assert np.isfinite(log).all()
        torch.save(model.state_dict(), ROOT / f"{mode}_{step}.pt")
        pd.DataFrame(log, columns=["seconds", "loss", "grad"]).to_csv(
            ROOT / f"{mode}_{step}.csv", index=False
        )
        rows.extend(evaluate(model.eval(), test_geo, test, kinds, mode, step))
        print(step, mode, np.median(log, axis=0), flush=True)
    if anchor:
        pd.DataFrame(rows).to_csv(ROOT / f"anchor_eval_{step}.csv", index=False)
    else:
        pd.DataFrame(rows).to_csv(ROOT / f"eval_{step}.csv", index=False)


if __name__ == "__main__":
    for step in STEPS:
        run(step)
        gc.collect()
        torch.cuda.empty_cache()
