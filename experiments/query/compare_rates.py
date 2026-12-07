"""Compare 10 Hz and original 20 Hz histories at identical queries and camera poses."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.query.verify import verify
from research_a.replay.snapshots import LEGACY, OUT, ROOT
from research_a.terrains.geometry import KINDS


def compare(kind):
    (path,) = (ROOT / "six_terrain_audit" / kind).glob("g1_walk_*_c??.npz")
    with np.load(path) as old, np.load(OUT / "logs" / path.name) as new:
        np.testing.assert_array_equal(new["camera_index"], old["camera_index"][::2])
        np.testing.assert_array_equal(new["ranges"], old["ranges"][::2])
        np.testing.assert_array_equal(new["q"], old["q"])
    with np.load(LEGACY / f"{kind}.npz") as f:
        d = {k: f[k][::2] if f[k].ndim and k != "offset" else f[k] for k in f.files}
    with np.load(OUT / f"{kind}.npz") as f:
        for k in ("t", "step", "truth_pose", "feet", "yaw", "course"):
            np.testing.assert_array_equal(d[k], f[k])
        np.testing.assert_array_equal(np.diff(f["step"]), 5)
    # Keep the original 20 Hz history at selected timestamps, including
    # observations from the intervening frames. Match the RNG stream in verify.
    with TemporaryDirectory() as tmp:
        np.savez(Path(tmp) / f"{kind}.npz", **d)
        return {"20hz": verify(kind, Path(tmp)), "10hz": verify(kind, OUT)}


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        results = dict(zip(KINDS, pool.map(compare, KINDS)))
    (OUT / "paired_rates.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
