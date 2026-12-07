"""Attribute validation improvement to event costs vs dense terms at fixed actions."""

import argparse
import json

import numpy as np
import torch

from experiments.actor import task_reward as task
from experiments.actor.train import load, validate
from experiments.world_model.return_gradient import frozen
from research_a.models.fixed_actor import Controller, FixedActor
from research_a.models.world_model import WorldModelIO
from scripts.collect_world_model import ROOT, digest


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser()
    parser.add_argument("--h8", choices=["edge", "uniform", "selective"])
    mode = parser.parse_args().h8
    out = ROOT / ("actor_h8_" + mode if mode else "actor_reward_v2")
    meta = json.loads((out / "training.json").read_text())
    assert digest(out / "best.pt") == meta["sha256"]
    io = WorldModelIO()
    ctrl = Controller(io.terrain.model).to(device)
    model = frozen(device)
    actor = FixedActor().to(device).eval()
    actor.load_state_dict(
        torch.load(out / "best.pt", map_location=device, weights_only=True)["actor"]
    )
    b = load("validation", io, device, meta["steps"])
    records = json.loads((ROOT / "audit.json").read_text())["validation"]["records"]
    task.build(b, {r["id"]: r for r in records})
    hits = (b["events"] > 0).any(dim=(1, 2)).cpu().numpy()

    def gain():
        return validate(b, model, ctrl, actor) - validate(b, model, ctrl, None)

    all_terms = gain()
    with np.load(out / "validation.npz") as f:
        np.testing.assert_allclose(all_terms, f["actor"] - f["base"], atol=1.0e-5)
    b["events"].zero_()
    dense = gain()
    np.testing.assert_allclose(dense[~hits], all_terms[~hits], atol=1e-6)
    result = {}
    for name, mask in (
        ("all", np.ones_like(hits)),
        ("touchdown", hits),
        ("other", ~hits),
    ):
        result[name] = dict(
            n=int(mask.sum()),
            total=float(all_terms[mask].mean()),
            dense=float(dense[mask].mean()),
            event=float((all_terms - dense)[mask].mean()),
        )
    print(result)
    (out / "event_gain.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
