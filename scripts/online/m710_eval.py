"""Check if an offline local response estimate produces physically useful actions."""

import gc
import time

import numpy as np
import pandas as pd
import torch
from m75_fork import experiment
from m76_audit import prepare
from m710_collect import ROOT, cases, velocities

from research_a.online.replay_adjoint import local_gradient, unit_direction
from research_a.online.viability import rollout


def gradients(c, split):
    key = c["case"]
    folder = ROOT / split
    actor, wm, geo, e, root, pulses, *_ = prepare(c, velocities(split))
    actor.requires_grad_(False)
    wm.requires_grad_(False)
    cut = c["K"] - c["at"]
    x = pulses.new_zeros(16, 29, requires_grad=True)
    with np.load(folder / f"{key}_0.npz") as z:
        record = {
            n: torch.tensor(z[n], device=e.device)
            for n in ("raw", "nxt", "target", "cmd", "scan", "bad")
        }
    first = root()
    torch.testing.assert_close(record["raw"][0], first.raw.repeat_interleave(16, 0))
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = rollout(
        actor,
        actor,
        wm,
        geo,
        e.joints,
        e.feedback_reward,
        first,
        pulses,
        cut,
        cut + 90,
        score_from=cut,
        prefix_pulse=x,
    )
    (g,) = torch.autograd.grad(value.mean(1).sum(), x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    local, err = local_gradient(
        actor,
        wm,
        geo,
        e.joints,
        e.feedback_reward,
        record,
        first.previous.repeat_interleave(16, 0),
        cut,
        pulses.flatten(0, 1),
    )
    torch.cuda.synchronize()
    print(
        "time",
        key,
        split,
        t - start,
        time.perf_counter() - t,
        "action check",
        err.item(),
        flush=True,
    )
    assert err < 0.0001 and torch.isfinite(local).all() and torch.isfinite(g).all()
    vote = unit_direction(local).view(16, 16, 29).mean(1)
    dirs = {
        "live": unit_direction(g).cpu().numpy(),
        "local": unit_direction(vote).cpu().numpy(),
    }
    np.savez(
        folder / f"{key}.dirs.npz",
        **dirs,
        vote=vote.cpu().numpy(),
        gradient=local.cpu().numpy(),
    )
    return dirs


def run(c, split):
    key = c["case"]
    out = ROOT / split
    dirs = gradients(c, split)
    rows = []
    for mode, d in dirs.items():
        for r in (-0.08, 0.08):
            gc.collect()
            torch.cuda.empty_cache()
            x = experiment(c, velocities(split), offset=0, prefix=d * r)
            x["radius"] = r
            x["mode"] = mode
            rows.append(x)
            print(split, key, mode, r, x.query("0<probe<9").safe.sum(), flush=True)
    pd.concat(rows, ignore_index=True).to_csv(out / f"{key}.physical.csv", index=False)


if __name__ == "__main__":
    import sys

    for split in sys.argv[1:]:
        assert split in ("check", "confirm")
        for c in cases():
            gc.collect()
            torch.cuda.empty_cache()
            run(c, split)
