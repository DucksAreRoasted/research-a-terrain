"""Record the two causal MuJoCo trajectories for every M7.7 direction."""

import gc
import json

import numpy as np
import torch
from m75_fork import OUT, experiment
from m76_audit import SRC

ROOT = OUT.parent / "m79"
BASE = OUT.parent / "m77"


def cases():
    result = {}
    for c in sorted(
        json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"],
        key=lambda c: c["at"],
    ):
        result.setdefault(c["case"].rsplit("_", 1)[0], c)
    return result.values()


def run(c, sign, *, velocity=None, directory=ROOT):
    key = c["case"]
    if velocity is None:
        velocity = np.loadtxt(SRC / "velocities.csv", delimiter=",")[16:]
    direction = np.load(BASE / f"{key}.npy")
    history = []

    def record(raw, cmd, scan, nxt, target, rec):
        history.append(
            [
                v.reshape(16, 2, 10, -1)[:, :, 1:9].reshape(256, -1).clone()
                for v in (
                    raw,
                    cmd,
                    scan,
                    nxt,
                    target,
                    rec["load"],
                    rec["bad"],
                    rec["risk"],
                )
            ]
        )

    d = experiment(c, velocity, offset=0, prefix=0.08 * sign * direction, record=record)
    d = d.query("0<probe<9")
    data = {
        k: torch.stack(v).cpu().numpy()
        for k, v in zip(
            ["raw", "cmd", "scan", "nxt", "target", "load", "bad", "risk"],
            zip(*history, strict=True),
            strict=True,
        )
    }
    assert all(np.isfinite(x).all() for x in data.values())
    np.savez(
        directory / f"{key}_{sign}.npz",
        **data,
        safe=d.safe.to_numpy(),
        soft=d.mj_soft.to_numpy(),
    )
    print(key, sign, d.safe.sum(), data["scan"].shape, flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for c in cases():
        for sign in [-1, 1]:
            gc.collect()
            torch.cuda.empty_cache()
            run(c, sign)
