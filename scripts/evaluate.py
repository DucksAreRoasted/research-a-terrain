"""Rebuild and audit all six 10 Hz recordings without training."""

import os
import subprocess
import sys

from research_a.paths import RESULTS
from research_a.simulation.sensors import CAMERA_HZ
from research_a.terrains.geometry import KINDS


def main():
    logs = RESULTS / f"research_a_{CAMERA_HZ}hz" / "logs"
    missing_maps = []
    for col in range(len(KINDS)):
        patch = f"test_r09_c{col:02d}"
        files = list(logs.glob(f"g1_walk_*_{patch}.npz"))
        if len(files) != 1:
            raise SystemExit(f"Expected one recording for {patch} under {logs}")
        raw = files[0]
        mapped = raw.with_name(raw.stem + "_mujoco_maps.npz")
        if not mapped.exists() or mapped.stat().st_mtime_ns < raw.stat().st_mtime_ns:
            missing_maps.append(raw)
        xml = RESULTS / "terrain_library" / "test" / f"{patch}.xml"
        if not xml.is_file():
            raise SystemExit(f"Missing {xml}. Run python -m research_a.terrains.library first.")
    if missing_maps:
        subprocess.run([sys.executable, "-m", "scripts.build_maps", *missing_maps], check=True)
    for module in (
        "research_a.replay.snapshots",
        "experiments.query.verify",
        "experiments.replay.verify_buffer",
        "experiments.replay.audit_fpm",
        "experiments.world_model.verify_world_model",
    ):
        subprocess.run(
            [sys.executable, "-m", module],
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            check=True,
        )


if __name__ == "__main__":
    main()
