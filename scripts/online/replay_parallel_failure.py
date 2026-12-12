"""Recheck an exact failed FP32 world update without simulator or optimizer activity."""

import argparse
import json
from pathlib import Path

import torch

from research_a.online.dynamics import new_model, training_losses
from research_a.online.env import flat_model
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, stage_specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("failure", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    cp = torch.load(args.failure, map_location="cpu", weights_only=True)
    run, cfg = cp["run"], cp["config"]
    if run.get("amp", "none") != "none":
        raise ValueError("Only the FP32 contact model is supported")
    atlas = TerrainCourse(stage_specs(run["transfer_stage"], "train", run["train_rows"], run["variants"],
                                      box_layout=run.get("box_layout", "v1")),
                          pit_floor=run["pit_floor"])
    model = new_model("cuda", cfg)
    model.load_state_dict(cp["model"])
    geo = CourseGeometry(flat_model(foot_sensors=True, terrain=atlas, ground_plane=False),
                         torch.device("cuda:0"), atlas.lookup("cuda:0"))
    geo.configure_world(cfg, atlas)
    batch = {k:v.cuda() for k,v in cp["batch"].items()}
    compiled = torch.compile(training_losses, fullgraph=True, dynamic=False, mode="reduce-overhead")
    rows = []
    for i, fn in enumerate([training_losses]+[compiled]*6):
        model.zero_grad(set_to_none=True)
        torch.compiler.cudagraph_mark_step_begin()
        loss = fn(model, geo, batch)[0]
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        if not i:
            reference = grad.clone()
        rows.append(dict(mode="compiled" if i else "eager", loss=loss.item(),
                         norm=grad.norm().item(),
                         relative_error=((grad-reference).norm()/reference.norm()).item()))
        del loss, grad
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
