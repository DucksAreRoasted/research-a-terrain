"""Collect one deterministic G1 walk per training and validation tile."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from research_a.paths import RESULTS
from research_a.robots.g1 import PLAYGROUND
from research_a.terrains.library import config_from_id, generate_patch
from scripts.collect import collect

ROOT = RESULTS / "world_model_v1"
SPLITS = ("train", "validation")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    manifest = RESULTS / "terrain_library/manifest.json"
    rows = json.loads(manifest.read_text())["patches"]
    expected = {
        f"{s}_r{i:02}_c{j:02}"
        for s, n, m in (("train", 12, 20), ("validation", 10, 6), ("test", 20, 6))
        for i in range(n)
        for j in range(m)
    }
    if len(rows) != 420 or {r["id"] for r in rows} != expected:
        raise ValueError("Incomplete library")
    for field in ("sha256_geometry", "id"):
        if len({r[field] for r in rows}) != 420:
            raise ValueError(f"Duplicate {field}")
    if len({r["config"]["seed"] for r in rows}) != 420:
        raise ValueError("Seed overlap")
    for r in rows:
        cfg = config_from_id(r["id"])
        if (
            r["split"] != r["id"].split("_")[0]
            or json.loads(json.dumps(asdict(cfg))) != r["config"]
        ):
            raise ValueError(r["id"])
        parts, _ = generate_patch(cfg)
        if (
            hashlib.sha256(
                b"".join(p.top.astype("<f8").tobytes() for p in parts)
            ).hexdigest()
            != r["sha256_geometry"]
        ):
            raise ValueError("Geometry mismatch " + r["id"])
    return [r for r in rows if r["split"] in SPLITS]


def log_path(r):
    return ROOT / r["split"] / "logs" / f"g1_walk_0deg_{r['id']}.npz"


def walk(r):
    path = log_path(r)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        p = collect(
            PLAYGROUND,
            0.0,
            0.55,
            Path(tmp),
            course=config_from_id(r["id"]),
            patch_id=r["id"],
        )
        p.replace(path)


def main():
    import onnxruntime

    rows = inventory()
    ROOT.mkdir(parents=True, exist_ok=True)
    sources = [
        PLAYGROUND / p
        for p in (
            "_src/locomotion/g1/xmls/g1_mjx_feetonly.xml",
            "_src/locomotion/g1/xmls/scene_mjx_feetonly_flat_terrain.xml",
            "experimental/sim2sim/onnx/g1_policy.onnx",
        )
    ]
    sources += [
        Path(p)
        for p in (
            "scripts/collect.py",
            "src/research_a/simulation/walking.py",
            "src/research_a/simulation/sensors.py",
            "src/research_a/terrains/library.py",
            "src/research_a/terrains/geometry.py",
            "src/research_a/robots/g1.py",
        )
    ]
    record = {
        "patches": rows,
        "library_sha256": digest(RESULTS / "terrain_library/manifest.json"),
        "unique_geometry_and_seed_including_test": 420,
        "source_sha256": {p.name: digest(p) for p in sources},
        "command_m_s": 0.55,
        "yaw_deg": 0,
        "noise": "none",
        "physics_hz": 500,
        "control_hz": 50,
        "camera": {
            "hz": 10,
            "size": [128, 80],
            "vfov_deg": 56,
            "pitch_down_deg": 47,
            "mount_m": [0.15, 0, 0.35],
        },
        "mujoco": mujoco.__version__,
        "onnxruntime": onnxruntime.__version__,
        "numpy": np.__version__,
    }
    path = ROOT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Collection settings changed; use a separate results root")
    path.write_text(json.dumps(record, indent=2) + "\n")
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(walk, rows))


if __name__ == "__main__":
    main()
