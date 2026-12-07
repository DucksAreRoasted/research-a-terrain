"""Detect shared deterministic transitions, retaining full episodes for rollouts."""

import hashlib
import json

import mujoco
import numpy as np

from research_a.models.world_model import WorldModelIO
from research_a.replay.buffer import ReplayBuffer
from research_a.robots.g1 import PLAYGROUND
from research_a.simulation.sensors import MujocoCamera, camera_rays
from research_a.simulation.walking import walking_scene
from research_a.terrain_query.truth import surface
from research_a.terrains.library import config_from_id
from scripts.collect_world_model import ROOT, SPLITS, digest


def fingerprints(*arrays):
    data = np.column_stack(arrays).astype("<f4")
    if not np.isfinite(data).all():
        raise ValueError("Invalid fingerprint input")
    data[data == 0] = 0
    return [hashlib.sha256(row.tobytes()).digest() for row in data]


def replay_empty(directory, record):
    tid = record["id"]
    path = directory / "logs" / f"g1_walk_0deg_{tid}.npz"
    if digest(path) != record["log_sha256"]:
        raise ValueError("Log changed")
    if not record["empty_frames"]:
        return []
    cam = MujocoCamera(
        walking_scene(PLAYGROUND, course=config_from_id(tid)), camera_rays()
    )
    result = []
    with np.load(path) as raw:
        indices = np.flatnonzero(~np.isfinite(raw["ranges"]).any(axis=(1, 2)))
        for i in indices:
            tick = int(raw["camera_index"][i])
            cam.data.qpos[:] = np.r_[raw["truth_pose"][tick], raw["q"][tick]]
            mujoco.mj_forward(cam.model, cam.data)
            if np.isfinite(cam.capture_current()).any():
                raise ValueError(f"Unexpected empty depth at {tid} frame {i}")
            result.append(
                {
                    "frame": int(i),
                    "tick": tick,
                    "seconds_to_end": (len(raw["t"]) - 1 - tick) * 0.002,
                    "no_hit": int((cam.ids < 0).sum()),
                    "robot_returns": int((cam.ids >= 0).sum()),
                }
            )
    return result


def main():
    audit = json.loads((ROOT / "audit.json").read_text())
    io = WorldModelIO()
    seen = set()
    report = {}
    for split in SPLITS:
        directory = ROOT / split
        if digest(directory / "buffer.npz") != audit[split]["buffer_sha256"]:
            raise ValueError("Buffer changed")
        buf = ReplayBuffer.load(directory / "buffer.npz")
        keys = set()
        masks = {}
        rows = []
        for ep, record in zip(buf.episodes, audit[split]["records"], strict=True):
            empty = replay_empty(directory, record)
            n = len(ep)
            items = [ep.get(i) for i in range(n)]
            x, y = io.encode_batch(
                {k: np.stack([r[k] for r in items]) for k in items[0]}
            )
            ids = fingerprints(x, y)
            zone = surface(ep.terrain_id).zone(ep.state[:n, :2])
            shared = np.array([k in seen for k in ids])
            keys.update(ids)
            masks[ep.terrain_id + "_obstacle"] = zone
            masks[ep.terrain_id + "_shared_train"] = shared
            rows.append(
                {
                    "id": ep.terrain_id,
                    "empty_depth_replayed": empty,
                    "unshared_windows": {
                        str(h): int(
                            (
                                ~np.lib.stride_tricks.sliding_window_view(
                                    shared, h
                                ).any(1)
                            ).sum()
                        )
                        for h in (1, 2, 4, 8, 16, 32)
                        if n >= h
                    },
                    "steps": n,
                    "shared": int(shared.sum()),
                    "obstacle": int(zone.sum()),
                    "shared_obstacle": int((zone & shared).sum()),
                }
            )
        np.savez_compressed(directory / "quality_masks.npz", **masks)
        report[split] = {
            key: sum(r[key] for r in rows)
            for key in ("steps", "shared", "obstacle", "shared_obstacle")
        }
        report[split].update(
            unique=len(keys),
            records=rows,
            unshared_windows={
                str(h): sum(r["unshared_windows"].get(str(h), 0) for r in rows)
                for h in (1, 2, 4, 8, 16, 32)
            },
        )
        print(split, {k: v for k, v in report[split].items() if k != "records"})
        seen.update(keys)
    (ROOT / "overlap.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
