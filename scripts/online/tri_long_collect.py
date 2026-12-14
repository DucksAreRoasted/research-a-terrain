"""P25: extend frozen P23 imagination only, preserving every candidate prefix."""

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


def trace(e, geo, state):
    foot, orient, vel, angular, _ = e.feedback_reward.foot_motion(state)
    p = geo.sole_points(foot, orient)
    h = geo.wm_map.query(p[..., :2])
    gap = p[..., 2] - h
    v = vel[:, :, None] + torch.linalg.cross(angular[:, :, None], p - foot[:, :, None])
    speed = v[..., :2].norm(dim=-1)
    near = (gap.abs() < 0.03) & (h > 0.08)
    return torch.stack(
        (near.any(-1).float(), (speed * near).sum(-1) / near.sum(-1).clamp_min(1)),
        dim=-1,
    )


@torch.no_grad()
def run(path, source, ref, out):
    cp, actor = load(path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    out.mkdir(parents=True, exist_ok=True)
    for split in ["A", "B"]:
        folder = source / split
        meta = json.loads((folder / "protocol.json").read_text())
        assert meta["sha256"] == SHA and meta["fork"] == FORK
        assert meta == json.loads((ref / f"{split}.json").read_text())
        with np.load(folder / "prefix.npz") as f:
            src = {k: torch.as_tensor(f[k], device="cuda") for k in f.files}
        for cm in [-2, -1, 1, 2]:
            file = out / f"{split}_{cm}.npz"
            if file.exists():
                raise FileExistsError(file)
            logs = {}

            def long(sensor, e, geo, actor, wm, hist, scan, pulse, logs=logs):
                terrain = geo.wm_map
                maps = longitudinal(terrain, grid(e.atlas, e.device, 1))
                impulse = torch.cat((pulse, torch.zeros_like(pulse)))
                try:
                    for name, t in maps.items():
                        geo.wm_map = t
                        obs = []
                        x = forecast(
                            sensor,
                            e,
                            geo,
                            actor,
                            wm,
                            hist,
                            scan,
                            impulse,
                            observe=lambda s, obs=obs: obs.append(trace(e, geo, s)),
                        )
                        key = "wm" if name == "base" else name
                        if name == "base":
                            original = x
                        torch.testing.assert_close(
                            x["wm_target"][0],
                            original["wm_target"][0],
                            atol=2e-6,
                            rtol=0,
                        )
                        for k in ("reward", "failed", "contact"):
                            logs[key + "_" + k] = x["wm_" + k].cpu().numpy()
                        logs[key + "_trace"] = torch.stack(obs).cpu().numpy()
                finally:
                    geo.wm_map = terrain
                return original

            simulate(
                cp,
                actor,
                wm,
                meta["templates"],
                (cm / 100, 0, 0, 0),
                src,
                meta["seed"],
                prediction_only=True,
                predictor=long,
            )
            with np.load(ref / file.name) as z:
                for key, v in logs.items():
                    if len(v) != 64 or not np.isfinite(v).all():
                        raise ValueError(key)
                    if key.endswith(("_failed", "_reward")):
                        np.testing.assert_allclose(v[:32], z[key], atol=2e-5, rtol=0)
            np.savez_compressed(file, **logs)
            print(file, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("path", "source", "ref", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
