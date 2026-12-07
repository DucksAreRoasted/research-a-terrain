"""Causal depth anchors and estimated proprioception for four-step imagination."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from research_a.models.world_model import WorldModelIO
from research_a.perception.frames import heading
from research_a.perception.odometry import contact_switches, estimate
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.simulation.sensors import MOUNT, camera_rays
from research_a.terrain_query.query import GRID
from scripts.collect_world_model import ROOT, digest

OUT = ROOT / "actor_fixed"


def snapshot(mem, pose, image, rays, t, step):
    rot, basis = heading(pose)
    layer = mem.sample_layers(
        organized_points(rays, image, MOUNT),
        pose,
        rot,
        basis,
        GRID @ basis + pose[:2],
        t,
        step,
    )
    return np.stack(
        [
            np.where(layer.valid, layer.height - pose[2] - mem.z_offset, 0),
            layer.valid,
            np.nan_to_num(layer.uncertainty_m, nan=0.05),
            layer.age_steps,
        ],
        -1,
    ).astype("f")


def prepare(record):
    tid = record["id"]
    split = tid.split("_")[0]
    path = ROOT / split / "logs" / f"g1_walk_0deg_{tid}.npz"
    if digest(path) != record["log_sha256"]:
        raise ValueError(tid)
    with np.load(path) as f:
        d = {
            k: f[k]
            for k in (
                "t",
                "q",
                "gyro",
                "accel",
                "foot_load",
                "initial_pose",
                "camera_index",
                "ranges",
            )
        }
    model = WorldModelIO().terrain.model
    poses = estimate(
        model,
        d["t"],
        d["q"],
        d["gyro"],
        d["accel"],
        contact_switches(d["foot_load"]),
        d["initial_pose"],
    )
    rays = camera_rays()
    mem = ShortTerrainMap(100)
    maps = []
    steps = []
    proprio = []
    for tick, image in zip(d["camera_index"], d["ranges"], strict=True):
        assert tick % 50 == 0
        step = int(tick // 10)
        if step + 4 > record["full_steps"]:
            break
        pose = poses[tick]
        layers = snapshot(mem, pose, image, rays, d["t"][tick], step)
        if not tick:
            continue
        steps.append(step)
        maps.append(layers)
        proprio.append(
            np.r_[
                pose,
                d["q"][tick],
                (pose[:3] - poses[tick - 1, :3]) / 0.002,
                d["gyro"][tick],
                (d["q"][tick] - d["q"][tick - 1]) / 0.002,
            ]
        )
    dest = OUT / "anchors" / f"{tid}.npz"
    np.savez(dest, step=steps, estimated=proprio, maps=maps)
    print(tid, len(maps), flush=True)


if __name__ == "__main__":
    (OUT / "anchors").mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / "audit.json").read_text())
    with ProcessPoolExecutor(10) as pool:
        list(
            pool.map(
                prepare, audit["validation"]["records"] + audit["train"]["records"]
            )
        )
