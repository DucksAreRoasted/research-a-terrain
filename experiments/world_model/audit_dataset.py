"""Audit all complete transitions and publish separate train/validation buffers."""

import csv
import json
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.replay.verify_buffer import audit
from experiments.world_model.verify_world_model import errors, physics_check
from research_a.models.world_model import WorldModelIO, integrate_state
from research_a.replay.buffer import ReplayBuffer
from research_a.terrain_query.truth import surface
from research_a.terrains.geometry import KINDS
from scripts.collect_world_model import ROOT, SPLITS, digest, inventory, log_path

HORIZONS = (1, 2, 4, 8, 16, 32)


def check(row):
    path = log_path(row)
    tid = row["id"]
    with np.load(path, allow_pickle=False) as raw:
        n = len(raw["t"])
        if (
            str(raw["patch_id"]) != tid
            or float(raw["speed"]) != 0.55
            or float(raw["yaw_deg"]) != 0
            or int(raw["camera_hz"]) != 10
        ):
            raise ValueError("Incorrect command, sensor rate or patch")
        np.testing.assert_array_equal(raw["camera_index"], np.arange(0, n, 50))
        for key, shape in (
            ("gyro", (n, 3)),
            ("accel", (n, 3)),
            ("foot_center_world", (n, 2, 3)),
        ):
            a = raw[key]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(key)
        depth = raw["ranges"]
        frames = len(depth)
        if (
            depth.shape != ((n + 49) // 50, 80, 128)
            or np.isinf(depth).any()
            or np.any(depth <= 0)
        ):
            raise ValueError("Bad depth")
        empty = int((~np.isfinite(depth).any(axis=(1, 2))).sum())
        np.testing.assert_allclose(
            np.linalg.norm(raw["truth_pose"][:, 3:], axis=1), 1, atol=1e-8, rtol=0
        )
    buf = ReplayBuffer.from_logs([path])
    ep = buf.episodes[0]
    io = WorldModelIO()
    work = ROOT / row["split"] / "episodes"
    work.mkdir(exist_ok=True, parents=True)
    with (work / f"{tid}.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "step",
                "start_tick",
                "end_tick",
                "dt_ms",
                "done",
                "has_prev",
                "left",
                "right",
                "next_left",
                "next_right",
                "action_error",
                "position_error",
            ]
        )
        out = audit(buf, 0, path, io.terrain, writer)
    steps = len(ep)
    items = [ep.get(i) for i in range(steps)]
    batch = {k: np.stack([r[k] for r in items]) for k in items[0]}
    x, y = io.encode_batch(batch)
    if (
        x.shape != (steps, 264)
        or y.shape != (steps, 72)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Nonfinite or malformed world-model tensors")
    np.testing.assert_array_equal(x[:, 70:99], ep.action[:steps])
    np.testing.assert_array_equal(x[0, 99:128], io.initial_target)
    np.testing.assert_array_equal(x[1:, 99:128], ep.action[: steps - 1])
    np.testing.assert_array_equal(y[:, 70:], ep.contact[1 : steps + 1])
    mask = x[:, 196:].astype(bool)
    np.testing.assert_array_equal(x[:, 128:196][~mask], 0)
    physics_check(io, ep.state[: steps + 1], x, y)
    err = errors(integrate_state(batch["state"], y[:, :70]), batch["next_state"])
    np.testing.assert_allclose(err, 0, atol=1e-10, rtol=0)
    changes = np.diff(ep.contact[: steps + 1].astype(int), axis=0)
    zone = surface(tid).zone(ep.state[:steps, :2])
    out.update(
        log_sha256=digest(path),
        level=row["level"],
        frames=frames,
        empty_frames=empty,
        obstacle_steps=int(zone.sum()),
        wm_invalid=int((~mask).sum()),
        max_roundtrip=float(err.max()),
        contact_lr=y[:, 70:].sum(0).astype(int).tolist(),
        touchdown_lr=(changes == 1).sum(0).tolist(),
        liftoff_lr=(changes == -1).sum(0).tolist(),
        end_x_m=float(ep.state[-1, 0]),
    )
    buf.save(work / f"{tid}.npz")
    (work / f"{tid}.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out


def task(row):
    try:
        data = check(row)
        print(row["id"], data["full_steps"], flush=True)
        return data
    except (AssertionError, ValueError, OSError, KeyError, RuntimeError):
        print(row["id"], traceback.format_exc(), flush=True)
        return None


def summary(rows):
    total = sum(r["full_steps"] for r in rows)
    result = {
        "episodes": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "windows": {
            str(h): sum(max(0, r["full_steps"] - h + 1) for r in rows) for h in HORIZONS
        },
        "partial_tails": sum(r["tail_ms"] > 0 for r in rows),
        "step_range": [
            min(r["full_steps"] for r in rows),
            max(r["full_steps"] for r in rows),
        ],
    }
    for k in (
        "frames",
        "empty_frames",
        "full_steps",
        "physics_intervals",
        "obstacle_steps",
        "wm_invalid",
        "terrain_points",
        "mask_mismatch",
    ):
        result[k] = sum(r[k] for r in rows)
    for k in ("contact_lr", "touchdown_lr", "liftoff_lr"):
        result[k] = np.sum([r[k] for r in rows], axis=0).tolist()
    for k in rows[0]:
        if k.startswith("max_"):
            result[k] = max(r[k] for r in rows)
    result["contact_pct_lr"] = (100 * np.array(result["contact_lr"]) / total).tolist()
    return result


def publish(split, rows):
    dest = ROOT / split
    buf = ReplayBuffer(
        [
            ReplayBuffer.load(dest / "episodes" / (r["id"] + ".npz")).episodes[0]
            for r in rows
        ]
    )
    temp = dest / "buffer.partial.npz"
    buf.save(temp)
    saved = ReplayBuffer.load(temp)
    if len(saved.episodes) != len(rows):
        raise ValueError("Episode count mismatch")
    for r, ep, original in zip(rows, saved.episodes, buf.episodes, strict=True):
        if r["id"] != ep.terrain_id or len(ep) != r["full_steps"]:
            raise ValueError("Buffer mismatch")
        for key in vars(original):
            np.testing.assert_array_equal(getattr(ep, key), getattr(original, key))
    s = summary(rows)
    for h in HORIZONS:
        sample = saved.sample(128, h, rng=108)
        np.testing.assert_array_equal(np.diff(sample["episode_id"], axis=1), 0)
        np.testing.assert_array_equal(np.diff(sample["step"], axis=1), 1)
        np.testing.assert_array_equal(sample["dt"], 0.02)
        np.testing.assert_array_equal(
            sample["next_state"][:, :-1], sample["state"][:, 1:]
        )
    temp.replace(dest / "buffer.npz")
    s["buffer_sha256"] = digest(dest / "buffer.npz")
    s["by_kind"] = {k: summary([r for r in rows if r["kind"] == k]) for k in KINDS}
    s["by_level"] = {
        str(k): summary([r for r in rows if r["level"] == k])
        for k in sorted({r["level"] for r in rows})
    }
    s["records"] = rows
    return s


def main():
    rows = inventory()
    if rows != json.loads((ROOT / "manifest.json").read_text())["patches"]:
        raise ValueError("Manifest mismatch")
    with ProcessPoolExecutor(12) as pool:
        data = list(pool.map(task, rows))
    failures = [r["id"] for r, d in zip(rows, data) if d is None]
    if failures:
        raise RuntimeError(f"Audit failed for {failures}")
    report = {
        s: publish(s, [d for r, d in zip(rows, data) if r["split"] == s])
        for s in SPLITS
    }
    (ROOT / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
