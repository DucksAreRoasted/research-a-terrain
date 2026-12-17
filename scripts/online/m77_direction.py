"""Paired early action derivatives versus measured late options, no fitting."""

import gc
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from m7_continuity import OUT, stack
from m7_forks import measure
from m7_score import scores
from m75_fork import experiment
from m76_audit import prepare

from research_a.online.viability import rollout

ROOT = OUT.parent / "m77"
RADII = (0.0, 0.02, -0.02, 0.08, -0.08)


def model(case, delay):
    actor, wm, geo, e, root, pulses, velocity, z = prepare(case)
    actor.requires_grad_(False)
    wm.requires_grad_(False)
    cut = case["K"] - case["at"]
    n, k, width = pulses.shape

    def run(x, trace=None):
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
            prefix_start=delay,
            trace=trace,
        )

    x = pulses.new_zeros(n, width, requires_grad=True)
    (grad,) = torch.autograd.grad(run(x).mean(1).sum(), x)
    assert torch.isfinite(grad).all()
    norm = grad.double().norm(dim=1, keepdim=True)
    direction = (grad / norm.clamp_min(1e-40)).float()
    rows = []
    view = SimpleNamespace(origins=e.origins[:1])
    with torch.no_grad():
        for radius in RADII:
            log = []

            def trace(i, state, cmd, load, target, log=log):
                bad = e.feedback_reward.termination(state, soft=False)
                if i < cut:
                    state = tuple(v.repeat_interleave(k, 0) for v in state)
                    cmd, load, bad = (
                        v.repeat_interleave(k, 0) for v in (cmd, load, bad)
                    )
                r = measure(view, geo, state, cmd, load, bad)
                r["bad"] = (
                    bad | (r["pos"][:, 0] < 0) | ((r["pos"][:, 1] - 4).abs() > 3.85)
                )
                log.append(r)

            soft = run(radius * direction, trace).cpu().numpy()
            data = stack(log)
            at = case["at"]
            for j in range(n * k):
                d = {
                    key: np.concatenate([z[key][at - 25 : at], data[key][:, j]])
                    for key in ("load", "sole", "foot", "bad", "vel", "cmd")
                }
                rows.append(
                    {
                        "radius": radius,
                        "trial": 16 + j // k,
                        "leg": j % k // 8,
                        "probe": 1 + j % 8,
                        "wm_soft": soft.flat[j],
                        "wm_safe": scores(d, cut + 25, case["foot"])[3],
                    }
                )
            print(case["case"], radius, soft.mean(), flush=True)
    df = pd.DataFrame(rows)
    df["grad"] = norm.cpu().numpy().flatten()[df.trial - 16]
    return df, direction.cpu().numpy(), velocity


def audit(case, delay=0):
    out = ROOT / "delayed" if delay else ROOT
    out.mkdir(exist_ok=True)
    key = case["case"]
    df, direction, v = model(case, delay)
    np.save(out / f"{key}.npy", direction)
    df.to_csv(out / f"{key}.wm.csv", index=False)
    parts = []
    for r in RADII:
        gc.collect()
        torch.cuda.empty_cache()
        frame = experiment(case, v, offset=0, prefix=r * direction, prefix_start=delay)
        frame["radius"] = r
        frame["trial"] += 16
        parts.append(frame)
        print(key, "MJ", r, frame.safe.mean(), flush=True)
    mj = pd.concat(parts, ignore_index=True)
    mj.query("probe==0 or probe==9").to_csv(out / f"{key}.controls.csv", index=False)
    paired = df.merge(mj, on=["radius", "trial", "leg", "probe"], validate="one_to_one")
    assert (
        len(paired) == len(df)
        and np.isfinite(paired[["wm_soft", "mj_soft"]]).all().all()
    )
    paired.to_csv(out / f"{key}.paired.csv", index=False)
    print(
        paired.groupby("radius")[["wm_soft", "wm_safe", "mj_soft", "safe"]].mean(),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--delayed",
        action="store_true",
        help="Move only the first pulse to K-10 for both earlier-start cases",
    )
    delayed = parser.parse_args().delayed
    ROOT.mkdir(exist_ok=True, parents=True)
    cases = {}
    for case in sorted(
        json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"],
        key=lambda x: x["at"],
    ):
        cases.setdefault(case["case"].rsplit("_", 1)[0], case)
    for case in cases.values():
        gc.collect()
        torch.cuda.empty_cache()
        delay = case["K"] - case["at"] - 10 if delayed else 0
        if not delayed or delay > 0:
            audit(case, delay)
