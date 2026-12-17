"""Test fixed M7.7 probes separately from new model-selected directions."""

import gc
import json

import numpy as np
import pandas as pd
import torch
from m75_fork import experiment
from m76_audit import prepare
from m77_direction import OUT, rollout
from m77_direction import ROOT as OLD
from m78_data import ROOT


def predict(case, anchor, fresh=None):
    key = case["case"]
    step = key.split("_")[0]
    actor, wm, geo, e, root, pulses, velocity, _ = prepare(case, fresh)
    actor.requires_grad_(False)
    wm.requires_grad_(False)
    cut = case["K"] - case["at"]
    old = torch.tensor(np.load(OLD / f"{key}.npy"), device=e.device)

    def run(x):
        return rollout(
            actor,
            actor,
            wm,
            geo,
            e.joints,
            e.feedback_reward,
            root(),
            pulses,
            cut,
            cut + 90,
            score_from=cut,
            prefix_pulse=x,
        ).mean(1)

    records = []
    directions = {}
    modes = ["anchor"] if anchor else ["absolute", "paired"]
    if fresh is not None:
        modes = ["original", "anchor"]
    for mode in modes:
        if mode != "original":
            wm.load_state_dict(
                torch.load(
                    ROOT / f"{mode}_{step}.pt", weights_only=True, map_location=e.device
                )
            )
        x = torch.zeros_like(old, requires_grad=True)
        (grad,) = torch.autograd.grad(run(x).sum(), x)
        norm = grad.double().norm(dim=1, keepdim=True)
        direction = (grad / norm.clamp_min(1e-40)).float()
        assert torch.isfinite(direction).all()
        directions[mode] = direction.cpu().numpy()
        if fresh is not None:
            continue
        for name, d in [("fixed", old), ("new", direction)]:
            for r in (-0.08, 0.08):
                value = run(r * d).cpu().numpy()
                assert np.isfinite(value).all()
                for j, score in enumerate(value):
                    records.append(
                        {
                            "case": key,
                            "mode": mode,
                            "probes": name,
                            "radius": r,
                            "trial": 16 + j,
                            "wm_soft": score,
                            "grad": norm[j, 0].item(),
                        }
                    )
    if fresh is not None:
        return directions, velocity
    if anchor:
        key += ".anchor"
    pd.DataFrame(records).to_csv(ROOT / f"{key}.wm.csv", index=False)
    np.savez(ROOT / f"{key}.npz", **directions)
    return directions, velocity


def run_case(case, anchor=False, fresh=None):
    key = case["case"]
    dirs, v = predict(case, anchor, fresh)
    out = ROOT
    if fresh is not None:
        out = ROOT / "fresh"
        np.savez(out / f"{key}.npz", **dirs)
    if anchor:
        key += ".anchor"
    frames = []
    for mode, d in dirs.items():
        for radius in [-0.08, 0.08]:
            gc.collect()
            torch.cuda.empty_cache()
            frame = experiment(case, v, offset=0, prefix=radius * d)
            frame["trial"] += 16
            frame["radius"] = radius
            frame["mode"] = mode
            frames.append(frame)
            print(key, mode, radius, frame.query("0<probe<9").safe.sum(), flush=True)
    pd.concat(frames, ignore_index=True).to_csv(
        out / f"{key}.physical.csv", index=False
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    fresh = None
    if parser.parse_args().fresh:
        fresh = np.random.default_rng(78097).uniform(-0.03, 0.03, (16, 2))
        (ROOT / "fresh").mkdir(exist_ok=True)
        np.savetxt(ROOT / "fresh/velocity.csv", fresh, delimiter=",")
    cases = {}
    for case in sorted(
        json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"],
        key=lambda c: c["at"],
    ):
        cases.setdefault(case["case"].rsplit("_", 1)[0], case)
    for case in cases.values():
        gc.collect()
        torch.cuda.empty_cache()
        run_case(case, fresh=fresh)
