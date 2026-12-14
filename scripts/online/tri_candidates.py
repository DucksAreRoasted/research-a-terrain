"""Rebuild per-candidate scores from archived D8500 forks, including unchosen actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research_a.online.dynamics import new_model
from scripts.online.tri_analyze import returns
from scripts.online.tri_bias import replay
from scripts.online.tri_factor import SHA, environment, load
from scripts.online.tri_probe import PULSES
from scripts.online.tri_summary import KINDS

KEY = ["row", "kind", "trial", "tick"]
TERMS = ("hiking_edge", "support", "speed")


def predicted_features(w, targets, contact):
    """Only model outputs. Shape [fork, four nonzero actions]."""
    n = targets.shape[1] // len(PULSES)

    def grid(x):
        return x.reshape(-1, n).T[:, :5]

    def diff(x):
        return x[:, 1:] - x[:, :1]

    def scores(k, h=32):
        return grid(returns(w[k][:h], w["failed"][:h]))

    r = scores("reward")
    feats = {"gain": diff(r), "baseline": np.broadcast_to(r[:, :1], (n, 4))}
    for k in TERMS:
        value = scores(k)
        feats[k] = diff(value)
        feats["base_" + k] = np.broadcast_to(value[:, :1], (n, 4))
    for h in (8, 16, 24):
        feats[f"gain{h}"] = diff(scores("reward", h))
    for k, v in [("foot", w["feet"]), ("action", targets), ("contact", contact)]:
        a = v.reshape(32, len(PULSES), n, -1)
        # The 12-step pulse is over. Compare imagined branch to imagined no-op.
        feats[k + "_spread"] = np.sqrt(
            np.mean((a[12:, 1:5] - a[12:, :1]) ** 2, axis=(0, 3))
        ).T
    feats["uncertain"] = grid((contact * (1 - contact)).mean((0, 2)))[:, 1:]
    feats["termination"] = grid(w["failed"].any(0))[:, 1:].astype(float)
    return feats


def candidates(z, w, row):
    n = len(z["keep"])
    f = predicted_features(w, z["wm_target"], z["wm_contact"])

    def truth(value):
        a = returns(value, z["failed"]).reshape(-1, n).T
        return a[:, 1:5] - a[:, :1]

    y = {"real": truth(z["reward"])}
    for term in TERMS:
        y["sim_" + term] = truth(z["real_" + term])
    idx = np.flatnonzero(z["keep"])
    d = pd.DataFrame({k: v[idx].ravel() for k, v in {**f, **y}.items()})
    d["row"] = row
    d["trial"] = np.repeat(z["lanes"][idx] // 6, 4)
    d["kind"] = np.repeat(np.array(KINDS)[z["lanes"][idx] % 6], 4)
    d["tick"] = np.repeat(z["ticks"][idx], 4)
    d["pulse"] = np.tile(np.arange(1, 5), len(idx))
    return d


@torch.no_grad()
def extract(cp, wm, root, row, seed, *, make_env=environment):
    with np.load(root / "factor" / f"row{row}.npz") as f:
        states, prev = f["state"], f["prev"]
    parts = []
    for file in sorted((root / "branches").glob(f"row{row}_*.npz")):
        with np.load(file) as f:
            z = dict(f)
        at = np.where(z["keep"], z["ticks"], 100)
        lane = z["lanes"]
        m = len(at) * len(PULSES)
        env, geo, _ = make_env(cp, row, m, seed, True)

        def batch(a, at=at, lane=lane, env=env):
            return torch.as_tensor(a[at, lane], device=env.device).repeat(
                len(PULSES), 1
            )

        w = replay(
            env,
            geo,
            wm,
            batch(states),
            batch(prev),
            torch.as_tensor(z["wm_target"], device=env.device),
            torch.zeros_like(torch.as_tensor(z["wm_contact"], device=env.device)),
        )
        np.testing.assert_allclose(w["reward"], z["wm_reward"], atol=2e-5)
        np.testing.assert_allclose(w["feet"], z["wm_feet"], atol=2e-5)
        np.testing.assert_array_equal(w["failed"], z["wm_failed"])
        parts.append(candidates(z, w, row))
    df = pd.concat(parts, ignore_index=True)
    ref = pd.read_csv(root / "branches" / f"row{row}.csv")
    if len(df) != 4 * len(ref) or df.duplicated(KEY + ["pulse"]).any():
        raise ValueError("Incomplete branch set")
    best = df.loc[df.groupby(KEY).gain.idxmax()].copy()
    best.loc[best.gain <= 0, ["pulse", "gain", "real"]] = 0
    check = ref.merge(best, on=KEY, validate="1:1")
    assert len(check) == len(ref)
    np.testing.assert_array_equal(check.choice, check.pulse)
    np.testing.assert_allclose(check.model, check.gain, atol=1e-6)
    np.testing.assert_allclose(check.physics, check.real, atol=1e-6)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    meta = json.loads((args.root / "factor/protocol.json").read_text())
    if meta["sha256"] != SHA:
        raise ValueError("Unknown checkpoint")
    cp, _ = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    df = pd.concat(
        [extract(cp, wm, args.root, r, meta["seed"]) for r in meta["rows"]],
        ignore_index=True,
    )
    print(len(df), "candidate records")
    df.to_csv(args.root / "candidates.csv", index=False)


if __name__ == "__main__":
    main()
