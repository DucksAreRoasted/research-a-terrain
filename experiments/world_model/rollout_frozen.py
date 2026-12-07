"""Frozen open-loop validation with logged actions and recomputed terrain."""

import json
import shutil

import mujoco
import numpy as np
import torch

from experiments.world_model.prepare_one_step import DEST
from experiments.world_model.verify_world_model import errors
from research_a.models.one_step import DynamicsMLP
from research_a.models.world_model import WorldModelIO, decode_output
from scripts.collect_world_model import digest

OUT = DEST.parent / "frozen_rollout"
MAX_H = 32


def lengths(terrain, steps, shared):
    """Largest consecutive clean prefix, including the start transition."""
    n = len(steps)
    limit = np.zeros(n, dtype=int)
    for i in range(n - 1, -1, -1):
        if shared[i]:
            continue
        follow = (
            i + 1 < n and terrain[i + 1] == terrain[i] and steps[i + 1] == steps[i] + 1
        )
        limit[i] = min(MAX_H, 1 + (limit[i + 1] if follow else 0))
    return limit


def soles(query, state):
    positions = np.empty((len(state), 2, 3))
    for i, s in enumerate(state):
        query.fk.qpos[:] = s[:36]
        mujoco.mj_kinematics(query.model, query.fk)
        normals = query.fk.geom_xmat[query.feet].reshape(2, 3, 3)[:, :, 2]
        positions[i] = (
            query.fk.geom_xpos[query.feet]
            - normals * query.model.geom_size[query.feet, 2, None]
        )
    return positions


def forecast(model, io, state, tid, action, prev, has_prev):
    x = io.build_input(state, action, prev, tid, has_prev).astype("f")
    out = model(torch.from_numpy(x)).numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite model output")
    return (*decode_output(state, out), x)


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    info = json.loads((DEST / "training.json").read_text())
    sha = info["checkpoint_sha256"]
    if (
        digest(DEST / "best.pt") != sha
        or digest(DEST / "validation.npz") != info["sha256"]["validation"]
    ):
        raise ValueError("Input changed")
    OUT.mkdir(exist_ok=True)
    frozen = OUT / "epoch43.pt"
    if not frozen.exists():
        shutil.copyfile(DEST / "best.pt", frozen)
    if digest(frozen) != sha:
        raise ValueError("Frozen checkpoint mismatch")
    evaluate_checkpoint(frozen, OUT, sha, info["sha256"]["validation"], 43)
    if digest(DEST / "best.pt") != sha:
        raise ValueError("Baseline changed")


@torch.inference_mode()
def evaluate_checkpoint(frozen, destination, sha, validation_hash, epoch):
    destination.mkdir(exist_ok=True, parents=True)
    if digest(frozen) != sha or digest(DEST / "validation.npz") != validation_hash:
        raise ValueError("Checkpoint or validation data changed")
    ckpt = torch.load(frozen, map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == epoch
    model = DynamicsMLP()
    model.load_state_dict(ckpt["state_dict"])
    model.eval().requires_grad_(False)
    io = WorldModelIO()
    d = dict(np.load(DEST / "validation.npz"))
    limit = lengths(d["terrain"], d["step"], d["shared"])
    expected = json.loads((DEST.parent / "overlap.json").read_text())["validation"][
        "unshared_windows"
    ]
    for h, n in expected.items():
        assert (limit >= int(h)).sum() == n
    # The model never receives reference states after initialization.
    actions = d["x"][:, 70:99].astype(float)
    prev = d["x"][:, 99:128].astype(float)
    ref_feet = soles(io.terrain, d["next_state"])
    state = d["state"].copy()
    now = d["contact"].astype(bool).copy()
    gt = d["y"][:, 70:].astype(bool)
    records = []
    for h in range(1, MAX_H + 1):
        start = np.flatnonzero(limit >= h)
        idx = start + h - 1
        prev_action = prev[start] if h == 1 else actions[idx - 1]
        predicted, prob, x = forecast(
            model,
            io,
            state[start],
            d["terrain"][start],
            actions[idx],
            prev_action,
            d["step"][idx] > 0,
        )
        if h == 1:
            np.testing.assert_array_equal(x, d["x"][start])
        feet = soles(io.terrain, predicted)
        e = errors(predicted, d["next_state"][idx])
        foot_delta = feet - ref_feet[idx]
        if not np.isfinite(e).all() or not np.isfinite(foot_delta).all():
            raise FloatingPointError("Invalid predicted state")
        records.append(
            {
                "start": start,
                "h": np.full(len(start), h, dtype=np.int16),
                "error": e,
                "foot_delta": foot_delta,
                "prob": prob,
                "prev_pred": now[start],
                "actual": gt[idx],
                "prev_actual": d["contact"][idx].astype(bool),
                "mask_changes": (x[:, 196:] != d["x"][idx, 196:]).sum(1),
            }
        )
        state[start] = predicted
        now[start] = prob >= 0.5
        print(h, len(start), np.percentile(e[:, 0], [50, 95, 100]), flush=True)
    if digest(frozen) != sha:
        raise ValueError("Checkpoint changed")
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, ckpt["state_dict"][k], rtol=0, atol=0)
    np.savez_compressed(
        destination / "endpoints.npz",
        **{k: np.concatenate([r[k] for r in records]) for k in records[0]},
        limit=limit,
        terrain=d["terrain"],
        kind=d["kind"],
        step=d["step"],
        zone=d["zone"],
        sha256=sha,
        validation_sha256=validation_hash,
    )


if __name__ == "__main__":
    main()
