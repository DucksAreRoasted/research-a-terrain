"""Rebuild historical sensor inputs. Never use future information as a feature."""

import gc
import time

import numpy as np
import pandas as pd
import torch
from m714_capture import actors, env, frame, unpack
from m717_eval import choose
from m718_data import ROOT, TEST

from research_a.online.recovery_student import features

BANK = ROOT.parent / "m716"
TRAIN = [
    ("unseen", level, seed)
    for first in (7171, 7181, 7191, 7201)
    for seed, level in enumerate(
        (0.93, 0.96, 0.99) if first == 7181 else (0.96, 0.98, 0.99, 0.97), first
    )
]


@torch.no_grad()
def extract(source, folder):
    seed = source[2]
    d = pd.read_csv(folder / f"{seed}.csv")
    cp, base, e, _, s = env(source, len(d))
    actor = actors(cp, base)[1]

    def tensor(v):
        return torch.tensor(v, device=e.device)

    j = tensor(d.j.to_numpy())
    at = tensor(d.start.to_numpy())
    with np.load(folder / f"{seed}.npz") as bank:
        b = {k: tensor(bank[k]) for k in ("raw", "prev", "act", "load", "cmd")}
    for lag in range(-200, 1, 5):
        idx = (at + lag).clamp_min(0)
        raw = b["raw"][idx, j]
        cmd = b["cmd"][idx, j]
        scan = s.observe(
            raw,
            (at + lag).masked_fill(at + lag < 0, 1),
            e.episode,
            200 + lag,
            command=cmd,
        )
    obs = frame(unpack(raw), e.joints.default, b["prev"][at, j])
    x = features(actor, obs, cmd, scan, b["load"][at - 1, j])
    replay = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
    error = (replay - b["act"][at, j]).abs().amax().item()
    assert error < 1e-4 and torch.isfinite(x).all(), error
    out = {"x": x.cpu().numpy()}
    if folder == BANK:
        value, _ = choose(np.load(folder / f"preview45_{seed}.npy")[:, :, 1, :9])
        out["target"] = value
        saved = pd.read_csv(folder / "teacher_choices.csv")
        np.testing.assert_array_equal(
            value.argmax(1), saved.loc[saved.seed == seed, "index"]
        )
    np.savez(ROOT / f"inputs_{seed}.npz", **out)
    print("inputs", seed, len(d), error, flush=True)


if __name__ == "__main__":
    for source in TRAIN + TEST:
        folder = BANK if source in TRAIN else ROOT
        while not (folder / f"{source[2]}.npz").exists():
            time.sleep(2)
        if not (ROOT / f"inputs_{source[2]}.npz").exists():
            gc.collect()
            torch.cuda.empty_cache()
            extract(source, folder)
