"""Kinematic upper-body perception benchmark over matched S and straight paths."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from experiments.mapping.walking_audit import score
from research_a.paths import RESULTS
from research_a.perception.observations import PELVIS_GRID, SOLE_GRID, TerrainWindows
from research_a.perception.short_map import organized_points
from research_a.robots.g1 import DEFAULT_MODEL, PLAYGROUND
from research_a.simulation.sensors import (
    CAMERA_HZ,
    MOUNT,
    MujocoCamera,
    camera_rays,
    yaw_rotation,
)
from research_a.simulation.walking import walking_scene
from research_a.terrains.generator import terrain_xml
from research_a.terrains.geometry import KINDS
from research_a.terrains.library import patch_config
from research_a.terrains.surface import Surface

OUTPUT = RESULTS / "upper_body_hover"
MESH_DIR = DEFAULT_MODEL.parent / "assets"
VIRTUAL_CENTERS = np.array([[0.0, 0.11], [0.0, -0.11]])


def upper_scene(cfg):
    root = ET.fromstring(walking_scene(PLAYGROUND, MESH_DIR, course=cfg))
    pelvis = root.find(".//body[@name='pelvis']")
    for side in ("left", "right"):
        pelvis.remove(pelvis.find(f"body[@name='{side}_hip_pitch_link']"))
    for name in ("keyframe", "contact", "actuator", "sensor"):
        root.remove(root.find(name))
    used = {g.get("mesh") for g in root.iter("geom")}
    asset = root.find("asset")
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name") not in used:
            asset.remove(mesh)
    return ET.tostring(root, encoding="unicode")


def trajectory(path, *, variable_speed=False, bob=False):
    frame = np.arange(12 * CAMERA_HZ + 1)
    t = frame / CAMERA_HZ
    x = 0.60 * t
    if variable_speed:
        omega = 2 * np.pi / 4
        x += (0.30 / omega) * np.sin(omega * t)
    amplitude = 0.60 if path == "s_curve" else 0.0
    k = 2 * np.pi / 4.8
    y = amplitude * np.sin(k * x)
    yaw = np.arctan(amplitude * k * np.cos(k * x))
    z = 1 + 0.10 * np.sin(np.pi * t) if bob else np.ones_like(x)
    xyz = np.column_stack([x, y, z])
    return t, xyz, yaw


def run(kind, path, out, *, variable_speed=False, bob=False):
    col = KINDS.index(kind)
    cfg = patch_config("test", 9, col)
    rays = camera_rays()
    camera = MujocoCamera(upper_scene(cfg), rays)
    assert mujoco.mj_name2id(camera.model, mujoco.mjtObj.mjOBJ_BODY, "left_hip_pitch_link") == -1
    windows = TerrainWindows(100, foothold_margin_m=0.04)
    surface = Surface(cfg)
    t, xyz, yaw = trajectory(path, variable_speed=variable_speed, bob=bob)
    suffix = ("_speed" if variable_speed else "") + ("_bob" if bob else "")
    stem = path + suffix
    rows = {}
    rotations = np.stack([yaw_rotation(angle) for angle in yaw])
    bases = rotations[:, :2, :2].transpose(0, 2, 1)
    depth_frames = []
    for j, (pos, angle, rot, basis) in enumerate(zip(xyz, yaw, rotations, bases, strict=True)):
        image = camera.capture(pos, angle)
        depth_frames.append(image.astype("f"))
        local = organized_points(rays, image, MOUNT)
        centers = VIRTUAL_CENTERS @ basis + pos[:2]
        result = windows.sample_at_centers(local, pos, centers, t[j], int(np.floor(t[j] * 50 + 1e-8)), rot, basis)
        for key, value in result.items():
            rows.setdefault(key, []).append(value)
    fields = {k: np.array(v) for k, v in rows.items()}
    folder = out / kind
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(
        kind=kind,
        patch=f"test_r09_c{col:02}",
        path=path,
        frames=len(t),
        variable_speed=variable_speed,
        bob=bob,
        path_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
    )
    ref_model = mujoco.MjModel.from_xml_string(terrain_xml(cfg))
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    for name, grid in (("front", windows.front), ("feet", windows.soles),
                       ("pelvis_grid", PELVIS_GRID), ("sole_grid", SOLE_GRID)):
        offsets = np.einsum("abi,tij->tabj", grid, bases)
        if name in ("front", "pelvis_grid"):
            xy = offsets + xyz[:, None, None, :2]
        else:
            center = np.einsum("si,tij->tsj", VIRTUAL_CENTERS, bases) + xyz[:, None, :2]
            xy = offsets[:, None] + center[:, :, None, None, :]
        truth = surface.sample(xy)
        zone = surface.zone(xy)
        relative_height = fields[name + "_height"]
        origin_z = xyz[:, 2] if name == "feet" else fields["front_origin_z"]
        if name in ("pelvis_grid", "sole_grid"):
            origin_z = fields["grid_origin_z"]
        height = relative_height + origin_z.reshape((-1,) + (1,) * (relative_height.ndim - 1))
        for n in np.random.default_rng(7).choice(truth.size, 256, replace=False):
            distance = mujoco.mj_ray(
                ref_model,
                ref_data,
                np.r_[xy.reshape(-1, 2)[n], 5.0],
                np.array([0.0, 0.0, -1.0]),
                None,
                True,
                -1,
                np.empty(1, np.int32),
            )
            np.testing.assert_allclose(truth.flat[n], 5.0 - distance if distance >= 0 else np.nan, atol=1e-5)
        fields[name + "_truth_world"] = truth.astype("f")
        report[name] = score(height, truth, zone)
        if name == "pelvis_grid":
            rear = grid[:, 0, 0] < 0
            report["pelvis_grid_rear"] = score(height[:, rear], truth[:, rear], zone[:, rear])
        if name == "feet":
            allowed = fields["feet_allowed"]
            report[name].update(
                allowed_over_void=int((allowed & zone & np.isnan(truth)).sum()),
                allowed_on_support=int((allowed & zone & np.isfinite(truth)).sum()),
            )
    (folder / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    if path == "s_curve":
        np.savez_compressed(
            folder / f"{stem}.npz",
            **fields,
            depth=np.array(depth_frames),
            t=t,
            xyz=xyz,
            yaw=yaw,
            control_step=np.floor(t * 50 + 1e-8).astype(int),
            camera_hz=CAMERA_HZ,
        )
    print(kind, stem, report["feet"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--path", nargs="+", choices=("s_curve", "straight"), default=("s_curve", "straight"))
    p.add_argument("--variable-speed", action="store_true")
    p.add_argument("--bob", action="store_true")
    args = p.parse_args()
    for kind in args.kind:
        for path in args.path:
            run(kind, path, args.output, variable_speed=args.variable_speed, bob=args.bob)
