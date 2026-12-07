"""Audit FPM labels independently of online observations and dynamics replay."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.mapping.walking_audit import touchdowns
from research_a.paths import RESULTS
from research_a.replay.buffer import read_log
from research_a.replay.fpm import labels
from research_a.robots.g1 import SIM_DT
from research_a.terrains.geometry import KINDS


def audit(path, patch, out):
    raw = read_log(path)
    if str(raw["patch_id"]) != patch:
        raise ValueError(f"Wrong recording for {patch}")
    with np.load(path, allow_pickle=False) as f:
        feet = f["foot_center_world"]
    pose, load = raw["truth_pose"], raw["foot_load"]
    status = str(raw["status"])
    args = {
        "load": load,
        "pose": pose,
        "feet": feet,
        "terminated": status == "lost upright posture",
    }
    a = labels(**args)
    reference = list(touchdowns(load, raw["t"]))
    # Independent forward scan and inverse yaw transform for every assigned target.
    ticks = a["tick"]
    for k, key in enumerate(("left", "right")):
        hits = [i for i, side in reference if side == k]
        np.testing.assert_array_equal(a[key], hits)
        expected = [next((i for i in hits if i > t), -1) for t in ticks]
        np.testing.assert_array_equal(a["next_tick"][:, k], expected)
        ok = np.array(expected) >= 0
        if not ok.any():
            continue
        p = pose[ticks[ok]]
        yaw = Rotation.from_quat(p[:, 3:], scalar_first=True).as_euler("ZYX")[:, 0]
        rot = Rotation.from_euler("z", yaw[:, None]).as_matrix()[:, :2, :2]
        world = p[:, :2] + np.einsum("nij,nj->ni", rot, a["xy"][ok, k])
        np.testing.assert_allclose(
            world, feet[np.array(expected)[ok], k, :2], atol=1e-10, rtol=0
        )
    valid = a["valid"]
    lead = (a["next_tick"] - ticks[:, None])[valid] * SIM_DT
    changes = {}
    event_changes = {}
    for name, opts in (
        ("swing_60ms", {"swing": 30}),
        ("swing_100ms", {"swing": 50}),
        ("continuous_20ms", {"gap": 0}),
    ):
        b = labels(**args, **opts)
        event_changes[name] = {
            key: {
                "added": np.setdiff1d(b[key], a[key]).tolist(),
                "dropped": np.setdiff1d(a[key], b[key]).tolist(),
            }
            for key in ("left", "right")
        }
        changes[name] = int(np.count_nonzero(b["next_tick"] != a["next_tick"]))
    np.savez_compressed(
        out / path.name,
        source=path.name,
        patch_id=patch,
        status=status,
        sim_dt=SIM_DT,
        **a,
    )
    outside = int(a["out_of_domain"].sum())
    return {
        "patch": patch,
        "status": status,
        "steps": len(ticks),
        "events_lr": [len(a["left"]), len(a["right"])],
        "valid_lr": valid.sum(axis=0).tolist(),
        "both": int(valid.all(axis=1).sum()),
        "terminated": int(a["terminated"].sum()),
        "truncated": int(a["truncated"].sum()),
        "outside": outside,
        "outside_rate": outside / (outside + int(valid.sum()))
        if lead.size or outside
        else None,
        "lead_ms_p50_p95_max": np.percentile(lead * 1000, [50, 95, 100]).tolist()
        if lead.size
        else None,
        "changed": changes,
        "event_changes_ticks": event_changes,
    }


def main():
    root = RESULTS / "research_a_10hz"
    out = root / "fpm_v1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for col, kind in enumerate(KINDS):
        patch = f"test_r09_c{col:02d}"
        (path,) = (root / "logs").glob(f"g1_walk_*_{patch}.npz")
        row = dict(kind=kind, **audit(path, patch, out))
        rows.append(row)
        print(patch, row["events_lr"], row["valid_lr"], row["changed"])
    (out / "audit.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
