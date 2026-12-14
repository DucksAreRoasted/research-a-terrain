"""P23: fixed pulse menu with closed-loop imagination and solver top-contact measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_a.online.dynamics import new_model
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_neighborhood import FORK, simulate
from scripts.online.tri_origin_holdout import longitudinal
from scripts.online.tri_probe import forecast
from scripts.online.tri_resolution_collect import grid
from scripts.online.tri_support import Top


class Landing(Top):
    def measure(self, state):
        out = super().measure(state)
        feet, orient = self.geo.feet(state)[:2]
        xy = (
            self.geo.sole_points(feet, orient)[..., :2]
            - self.e.origins[:, None, None, :2]
        )
        x, _, y, w = self.params[:, :, None, None].unbind(1)
        stair = w == 0
        length = torch.where(stair, 8 - x, 0.40)
        width = torch.where(stair, 8.0, w)
        dx = xy[..., 0] - x
        margin = torch.minimum(
            torch.minimum(dx, length - dx), width / 2 - (xy[..., 1] - 4 - y).abs()
        )
        out["margin"] = margin.amin(-1)
        out["outside"] = (margin < 0).float().mean(-1)
        return out


def predict(sensor, e, geo, actor, wm, hist, scan, pulse):
    original = geo.wm_map
    maps = longitudinal(original, grid(e.atlas, e.device, 1))
    logs = {}
    try:
        for name, terrain in maps.items():
            geo.wm_map = terrain
            x = forecast(sensor, e, geo, actor, wm, hist, scan, pulse)
            if name == "base":
                logs = x
            else:
                torch.testing.assert_close(
                    x["wm_target"][0], logs["wm_target"][0], rtol=0, atol=2e-6
                )
                logs[name + "_reward"] = x["wm_reward"]
                logs[name + "_failed"] = x["wm_failed"]
    finally:
        geo.wm_map = original
    return logs


@torch.no_grad()
def run(path, source, out, repeat):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=False)
    for split in ["A", "B"]:
        folder = source / split
        meta = json.loads((folder / "protocol.json").read_text())
        assert meta["sha256"] == SHA and meta["fork"] == FORK
        (out / f"{split}.json").write_text(json.dumps(meta, indent=2) + "\n")
        order = np.roll(
            np.arange(len(meta["eligible"])).reshape(-1, 6), repeat, axis=0
        ).ravel()
        with np.load(folder / "prefix.npz") as f:
            src = {
                k: torch.as_tensor(
                    f[k][:, order] if k == "photos" else f[k][order], device="cuda"
                )
                for k in f.files
            }
        ids = (order[None, :] + np.arange(6)[:, None] * len(order)).ravel()
        undo = np.argsort(ids)
        for cm in meta["shifts_cm"]:
            edit = (cm / 100, 0, 0, 0) if cm else "center"
            z = simulate(
                cp,
                actor,
                wm,
                meta["templates"],
                edit,
                src,
                meta["seed"],
                observer=Landing(),
                followup=192,
                predictor=predict if not repeat else forecast,
            )
            keys = [
                "reward",
                "failed",
                "x",
                "load",
                "slip",
                "margin",
                "outside",
                "upright",
                "wm_reward",
                "wm_failed",
            ]
            if not repeat:
                keys.extend(k for k in z if k.startswith(("p10_", "p20_", "p30_")))
            data = {k: z[k][:, undo] for k in keys}
            if cm == 0:
                with np.load(folder / "center.npz") as f:
                    np.testing.assert_allclose(
                        data["wm_reward"], f["wm_reward"], atol=2e-5, rtol=0
                    )
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ValueError("Nonfinite branch")
            np.savez_compressed(out / f"{split}_{cm}.npz", **data)
            print(split, cm, repeat, data["failed"].any(0).sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "source", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--repeat", type=int, default=0)
    args = p.parse_args()
    run(args.path, args.source, args.out, args.repeat)
