"""Reload the best checkpoint and compare 20 ms forecasts in physical units."""

import json

import mujoco
import numpy as np
import torch

from experiments.world_model.prepare_one_step import DEST
from experiments.world_model.verify_world_model import errors, stats
from research_a.models.one_step import DynamicsMLP
from research_a.models.world_model import WorldModelIO, decode_output
from scripts.collect_world_model import digest


def binary(actual, pred):
    tp = int((actual & pred).sum())
    fp = int((~actual & pred).sum())
    fn = int((actual & ~pred).sum())
    return {
        "positive": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def scores(e, now, actual, pred):
    return {
        "steps": len(e),
        "state": stats(e),
        "contact": binary(actual, pred),
        "left": binary(actual[:, 0], pred[:, 0]),
        "right": binary(actual[:, 1], pred[:, 1]),
        "touchdown": binary(~now & actual, ~now & pred),
        "liftoff": binary(now & ~actual, now & ~pred),
        "switches": binary(now != actual, now != pred),
    }


def constant_velocity(state):
    model = WorldModelIO().terrain.model
    vel = state.copy()
    for row in vel:
        mujoco.mj_integratePos(model, row[:36], row[36:], 0.02)
    return vel


def main():
    torch.set_num_threads(6)
    info = json.loads((DEST / "training.json").read_text())
    if (
        digest(DEST / "validation.npz") != info["sha256"]["validation"]
        or digest(DEST / "best.pt") != info["checkpoint_sha256"]
    ):
        raise ValueError("Run artifact mismatch")
    d = dict(np.load(DEST / "validation.npz"))
    valid = ~d["shared"]
    state = d["state"]
    now = d["contact"].astype(bool)
    actual = d["y"][:, 70:].astype(bool)
    ckpt = torch.load(DEST / "best.pt", map_location="cpu", weights_only=True)
    model = DynamicsMLP()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        output = model(torch.from_numpy(d["x"])).numpy()
    if not np.isfinite(output).all():
        raise ValueError("Invalid forecast")
    predicted, prob = decode_output(state, output)
    mse = float(
        np.mean(
            ((output[valid, :70] - d["y"][valid, :70]) / model.y_scale.numpy()) ** 2
        )
    )
    bce = float(
        np.logaddexp(0, output[valid, 70:] * (1 - 2 * d["y"][valid, 70:])).mean()
    )
    objective = mse + info["config"]["contact_weight"] * bce
    np.testing.assert_allclose(
        objective, info["history"][ckpt["epoch"] - 1]["validation"][0], rtol=1e-4
    )
    groups = {
        "unshared": valid,
        "obstacle": valid & d["zone"],
        "all": np.ones(len(valid), bool),
        "switch": valid & (now != actual).any(1),
        "steady": valid & (now == actual).all(1),
    }
    for name in np.unique(d["kind"]):
        groups[name] = valid & (d["kind"] == name)
        groups[name + "_obstacle"] = groups[name] & d["zone"]
    report = {"epoch": ckpt["epoch"], "mse": mse, "bce": bce, "objective": objective}
    for name, next_state, contact in (
        ("model", predicted, prob >= 0.5),
        ("hold", state, now),
        ("velocity", constant_velocity(state), now),
    ):
        e = errors(next_state, d["next_state"])
        report[name] = {
            k: scores(e[s], now[s], actual[s], contact[s]) for k, s in groups.items()
        }
    np.savez_compressed(
        DEST / "predictions.npz",
        terrain=d["terrain"],
        step=d["step"],
        unshared=valid,
        obstacle=d["zone"],
        output=output,
        probability=prob,
        actual=actual,
        error=errors(predicted, d["next_state"]),
    )
    (DEST / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("epoch", ckpt["epoch"], "reloaded loss", objective)
    for k in ("model", "hold", "velocity"):
        a = report[k]["unshared"]
        print(k, a["state"]["mean"], a["contact"]["f1"], a["switches"])


if __name__ == "__main__":
    main()
