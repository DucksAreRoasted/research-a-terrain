"""D8500 fixed-target replay, changing only terrain inputs to the world model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.online.dynamics import new_model
from research_a.online.wm_terrain import RESOLUTION, G1Terrain, versions
from research_a.perception.gpu_depth import terrain_ray_mesh
from scripts.online.tri_bias import replay
from scripts.online.tri_factor import SHA, course_environment, load
from scripts.online.tri_neighborhood import parameters, scene, validate


@wp.kernel
def raster(mesh: wp.uint64, step: float, result: wp.array2d(dtype=float)):
    i, j = wp.tid()
    origin = wp.vec3(float(i) * step, float(j) * step, 10.0)
    q = wp.mesh_query_ray(mesh, origin, wp.vec3(0.0, 0.0, -1.0), 20.0)
    result[i, j] = 10.0 - q.t if q.result else 0.0


class Fine(G1Terrain):
    def __init__(self, h, scale):
        super().__init__(h)
        self.scale = scale

    def query(self, xy):
        return super().query(xy * self.scale)


def grid(atlas, device, cm):
    step = cm / 100
    mesh = terrain_ray_mesh(atlas, device)
    shape = tuple(round(float(v + 8) / step) + 1 for v in atlas.origins[:, :2].max(0))
    h = torch.empty(shape, device=device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(device))
    wp.launch(
        raster,
        shape,
        [mesh.id, step, wp.from_torch(h)],
        device=str(device),
        stream=stream,
    )
    wp.synchronize_stream(stream)
    return Fine(h, RESOLUTION / step)


class Mixed:
    def __init__(self, feature, contact):
        self.features = feature.features
        self.gap = contact.gap


@torch.no_grad()
def collect(cp, wm, source, ref, out, split, *, variants=None):
    folder = source / split
    meta = json.loads((folder / "protocol.json").read_text())
    assert meta["sha256"] == SHA
    templates = meta.get("templates", split)
    with np.load(folder / "prefix.npz") as f:
        n = len(f["keep"])
        assert f["keep"].all()
        start, prev = (
            torch.as_tensor(a, device="cuda").repeat(6, 1)
            for a in [f["photos"][-1], f["prev"]]
        )
    with np.load(folder / "center.npz") as f:
        target = torch.as_tensor(f["wm_target"], device="cuda")
        labels = torch.zeros_like(torch.as_tensor(f["wm_contact"], device="cuda"))
    for cm in [0, -2, 2, -1, 1]:
        edit = (cm / 100, 0, 0, 0)
        atlas = scene(templates, edit)
        e, geo, _ = course_environment(cp, atlas, 6 * n, meta["seed"], True)
        validate(e, geo, parameters(templates, edit))
        coarse = geo.wm_map
        if cm == 0:
            center = coarse
        fine = grid(atlas, e.device, 1)
        mid = grid(atlas, e.device, 2)
        for g in (mid, fine):
            torch.testing.assert_close(
                g.h[:: int(g.scale), :: int(g.scale)], coarse.h, rtol=0, atol=1e-5
            )
        arms = {
            "base": coarse,
            "cm2": mid,
            "cm1": fine,
            "features": Mixed(fine, coarse),
            "contact": Mixed(coarse, fine),
            "reward_only": center,
        }
        if variants is not None:
            arms = variants(coarse, fine)
        logs = {}
        for name, terrain in arms.items():
            geo.wm_map = terrain
            x = replay(e, geo, wm, start, prev, target, labels)
            if name == "base":
                with np.load(ref / f"{split}_{cm}_0.npz") as f:
                    np.testing.assert_allclose(
                        x["reward"], f["wm_reward"], rtol=0, atol=2e-5
                    )
                    np.testing.assert_array_equal(x["failed"], f["wm_failed"])
            fields = (
                ["reward", "failed"]
                if variants is not None
                else ["reward", "failed", "feet", "speed", "support", "hiking_edge"]
            )
            for k in fields:
                if not np.isfinite(x[k]).all():
                    raise ValueError("Nonfinite replay")
                logs[name + "_" + k] = x[k]
        if variants is None:
            if cm == 0:
                center_feet = logs["base_feet"]
            np.testing.assert_array_equal(center_feet, logs["reward_only_feet"])
        np.savez_compressed(out / f"{split}_{cm}.npz", **logs)
        print(split, cm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "source", "ref", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cp, _ = load(args.path)
    assert versions(cp["config"]) == ("g1", "g1")
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for split in ["dev", "test"]:
        collect(cp, wm, args.source, args.ref, args.out, split)
