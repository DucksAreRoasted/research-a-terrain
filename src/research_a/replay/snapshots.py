"""Freeze causal research A snapshots from the existing G1 camera logs."""

import argparse
import json

import mujoco
import numpy as np

from research_a.paths import RESULTS
from research_a.perception.frames import heading
from research_a.perception.observations import sole_bases
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.robots.g1 import FEET_NAMES, PLAYGROUND
from research_a.simulation.sensors import CAMERA_HZ, MOUNT, camera_rays
from research_a.simulation.walking import walking_scene
from research_a.terrain_query.query import GRID, OFFSET, PITCH
from research_a.terrains.geometry import KINDS, CourseConfig

ROOT = RESULTS
OUT = ROOT / f"research_a_{CAMERA_HZ}hz"
LEGACY = ROOT / "research_a"


def output_dir():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-20hz",
        action="store_true",
        help="Use original 20 Hz logs and output directory",
    )
    return LEGACY if parser.parse_args().legacy_20hz else OUT


def replay(kind, out=OUT):
    if out == LEGACY:
        (path,) = (ROOT / "six_terrain_audit" / kind).glob("g1_walk_*_c??.npz")
    else:
        (path,) = (out / "logs").glob(f"g1_walk_*_r09_c{KINDS.index(kind):02d}.npz")
    raw = dict(np.load(path))
    maps = np.load(path.with_name(path.stem + "_mujoco_maps.npz"))
    cfg = CourseConfig(**json.loads(str(raw["course_json"])))
    model = mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND, course=cfg))
    fk = mujoco.MjData(model)
    ids = [model.geom(name).id for name in FEET_NAMES]
    memory = ShortTerrainMap(100)
    rays = camera_rays()
    idx = raw["camera_index"]
    hz = 20 if out == LEGACY else CAMERA_HZ
    np.testing.assert_allclose(np.diff(raw["t"][idx]), 1 / hz, atol=1e-8)
    np.testing.assert_array_equal(raw["t"][idx], maps["t"])
    if cfg.kind != kind:
        raise ValueError(f"Expected {kind}, got {cfg.kind}")
    result = {
        "height": [],
        "valid": [],
        "uncertainty_m": [],
        "age_steps": [],
        "feet": [],
        "yaw": [],
    }
    for i, pose, image in zip(idx, maps["estimated_pose"], raw["ranges"], strict=True):
        rot, basis = heading(pose)
        layers = memory.sample_layers(
            organized_points(rays, image, MOUNT),
            pose,
            rot,
            basis,
            GRID @ basis + pose[:2],
            raw["t"][i],
            raw["control_step"][i],
        )
        result["height"].append(
            (layers.height - (pose[2] + memory.z_offset)).astype("f")
        )
        for name in ("valid", "uncertainty_m", "age_steps"):
            result[name].append(getattr(layers, name))
        fk.qpos[:7], fk.qpos[7:] = pose, raw["q"][i]
        mujoco.mj_forward(model, fk)
        result["feet"].append((fk.geom_xpos[ids, :2] - pose[:2]) @ basis.T)
        axes = sole_bases(fk.geom_xmat[ids], basis)[:, 0] @ basis.T
        result["yaw"].append(np.arctan2(axes[:, 1], axes[:, 0]))
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"{kind}.npz",
        camera_hz=hz,
        **result,
        truth_pose=maps["truth_pose"],
        step=maps["control_step"],
        course=raw["course_json"],
        t=maps["t"],
        pitch=PITCH,
        offset=OFFSET,
    )
    print(kind, len(idx), flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    out = output_dir()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(replay, KINDS, [out] * len(KINDS)))
