"""P5 matched obstacle-side interventions with solver-level top contact tracking."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_a.online.foot_loads import FootLoads
from scripts.online.tri_neighborhood import (
    FORK,
    PULSES,
    SHA,
    load,
    new_model,
    parameters,
    prefix,
    simulate,
)

LAYOUTS = tuple(
    (x, h, sign * y, w)
    for x, h, y, w in [
        (1.882, 0.115, 0.072, 0.36),
        (1.902, 0.14, 0.055, 0.32),
        (1.892, 0.155, 0.092, 0.40),
    ]
    for sign in [1, -1]
)
# Positive offsets move the corresponding boundary inward.
SHIFTS = {
    "center": (0, 0),
    "left_in": (0.03, 0),
    "left_out": (-0.03, 0),
    "right_in": (0, 0.03),
    "right_out": (0, -0.03),
    "narrow": (0.03, 0.03),
    "wide": (-0.03, -0.03),
    "shift_right": (0.03, -0.03),
    "shift_left": (-0.03, 0.03),
}


def change(left, right):
    return (0, 0, (right - left) / 2, -left - right)


class Top:
    def attach(self, e, geo, params):
        self.e = e
        self.geo = geo
        ids = torch.tensor(
            [e.model.geom(f"course_{i:02d}_0001").id for i in range(6)], device=e.device
        )
        self.params = e.qpos.new_tensor(params).repeat(e.num_envs // 6, 1)
        self.loads = e.contact_observer = FootLoads(
            e, top_geoms=ids.repeat(e.num_envs // 6)
        )

    def measure(self, state):
        feet, orient = self.geo.feet(state)[:2]
        xy = (
            self.geo.sole_points(feet, orient)[..., :2]
            - self.e.origins[:, None, None, :2]
        )
        x, _, y, w = self.params[:, :, None, None].unbind(1)
        lateral = w / 2 - (xy[..., 1] - 4 - y).abs()
        longitudinal = 0.20 - (xy[..., 0] - x - 0.20).abs()
        return {
            "load": self.loads.output[..., :3].sum(-1),
            "slip": self.loads.slip.clone(),
            "margin": lateral.amin(-1),
            "outside": (torch.minimum(lateral, longitudinal) < 0).float().mean(-1),
            "upright": state[1][:, 2, 2],
        }


@torch.no_grad()
def run(checkpoint, out):
    seed = 666
    torch.manual_seed(seed)
    cp, actor = load(checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(exist_ok=False, parents=True)
    src = prefix(cp, actor, LAYOUTS, 144, seed)
    print("eligible", src["keep"].sum(), src["clearance"].min(), flush=True)
    np.savez_compressed(
        out / "prefix.npz", **{k: v.cpu().numpy() for k, v in src.items()}
    )
    meta = {
        "sha256": SHA,
        "seed": seed,
        "fork": FORK,
        "modes": PULSES,
        "geometries": {k: parameters(LAYOUTS, change(*v)) for k, v in SHIFTS.items()},
    }
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    for name, shift in SHIFTS.items():
        edit = "center" if name == "center" else change(*shift)
        z = simulate(cp, actor, wm, LAYOUTS, edit, src, seed, observer=Top())
        hit = (z["load"] > 20).any((0, 2, 3))
        print(name, hit.sum(), z["failed"].any(0).sum(), z["load"].max(), flush=True)
        if not hit.any() or not np.isfinite(z["slip"]).all():
            raise ValueError("Check contact filtering")
        np.savez_compressed(out / f"{name}.npz", **z)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.checkpoint, args.out)
