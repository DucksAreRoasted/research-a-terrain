"""Oracle-increment audit of the 264 -> 72 interface. No learned weights."""

import csv
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from research_a.models.world_model import WorldModelIO, integrate_state
from research_a.paths import RESULTS
from research_a.replay.buffer import ReplayBuffer

ROOT = RESULTS / "research_a_10hz"
DEST = ROOT / "world_model_io"
NAMES = (
    "position_m",
    "rotation_rad",
    "linear_velocity_m_s",
    "angular_velocity_rad_s",
    "joint_rad",
    "joint_velocity_rad_s",
)


def errors(a, b):
    # Orientation distance on SO(3), so q and -q describe the same pose.
    ra = Rotation.from_quat(a[:, 3:7], scalar_first=True)
    rb = Rotation.from_quat(b[:, 3:7], scalar_first=True)
    diff = a.astype(float) - b
    return np.column_stack(
        [
            np.linalg.norm(diff[:, :3], axis=1),
            (ra.inv() * rb).magnitude(),
            np.linalg.norm(diff[:, 36:39], axis=1),
            np.linalg.norm(diff[:, 39:42], axis=1),
            abs(diff[:, 7:36]).max(1),
            abs(diff[:, 42:]).max(1),
        ]
    )


def stats(e):
    return {
        k: dict(zip(NAMES, map(float, v)))
        for k, v in (
            ("max", e.max(0)),
            ("p95", np.percentile(e, 95, axis=0)),
            ("mean", e.mean(0)),
        )
    }


def transform(s, pose):
    result = s.copy()
    r = Rotation.from_rotvec([0.0, 0.0, pose[3]])
    result[:, :3] = r.apply(s[:, :3]) + pose[:3]
    result[:, 3:7] = (r * Rotation.from_quat(s[:, 3:7], scalar_first=True)).as_quat(
        scalar_first=True
    )
    result[:, 36:39] = r.apply(s[:, 36:39])
    return result


def physics_check(io, states, x, y):
    model = io.terrain.model
    data = mujoco.MjData(model)
    body = model.body("pelvis").id
    vel = np.empty((len(states), 6))
    dif = np.empty((len(y), 35))
    for j, s in enumerate(states):
        data.qpos[:], data.qvel[:] = s[:36], s[36:]
        mujoco.mj_forward(model, data)
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_XBODY, body, vel[j], 0
        )
        if j:
            mujoco.mj_differentiatePos(
                model, dif[j - 1], 1.0, states[j - 1, :36], s[:36]
            )
    r = Rotation.from_quat(states[:-1, 3:7], scalar_first=True)
    np.testing.assert_allclose(
        x[:, 6:9], r.inv().apply(vel[:-1, 3:]), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        x[:, 9:12], r.inv().apply(vel[:-1, :3]), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(y[:, 3:6], dif[:, 3:6], atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        y[:, 6:9], r.inv().apply(np.diff(vel[:, 3:], axis=0)), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        y[:, 9:12], r.inv().apply(np.diff(vel[:, :3], axis=0)), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(y[:, 12:41], dif[:, 6:], atol=1e-11, rtol=0)


def audit(io, buffer, eid, writer, aggregate):
    ep = buffer.episodes[eid]
    n = len(ep)
    rows = [buffer.get(eid, j) for j in range(n)]
    batch = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    x, y = io.encode_batch(batch)
    assert x.shape == (n, 264) and y.shape == (n, 72)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.testing.assert_array_equal(x[:, 70:99], ep.action[:n])
    np.testing.assert_array_equal(x[0, 99:128], io.initial_target)
    np.testing.assert_array_equal(x[1:, 99:128], ep.action[: n - 1])
    np.testing.assert_array_equal(y[:, 70:], ep.contact[1 : n + 1])
    mask = x[:, 196:].astype(bool)
    assert np.all(x[:, 128:196][~mask] == 0)
    physics_check(io, ep.state[: n + 1], x, y)
    result = {
        "steps": n,
        "windows": n - 31,
        "invalid_heights": int((~mask).sum()),
        "invariance": {},
    }
    for name, pose in (
        ("translation", [7.1, -3.8, 1.25, 0.0]),
        ("yaw", [0.0, 0.0, 0.0, 1.137]),
        ("combined", [-2.4, 5.9, -0.53, -2.13]),
    ):
        moved = dict(batch)
        for key in ("state", "next_state"):
            moved[key] = transform(batch[key], pose)
        xm, ym = io.encode_batch(moved, tile_pose=pose)
        result["invariance"][name] = {
            "input_max": float(abs(xm - x).max()),
            "target_max": float(abs(ym - y).max()),
            "mask_changes": int(np.count_nonzero(xm[:, 196:] != x[:, 196:])),
        }
        np.testing.assert_allclose(xm, x, atol=1e-10, rtol=0)
        np.testing.assert_allclose(ym, y, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            errors(integrate_state(moved["state"], y[:, :70]), moved["next_state"]),
            0,
            atol=1e-10,
        )
    for dtype in (np.float64, np.float32):
        name = np.dtype(dtype).name
        # Quantize the oracle deltas once. No intermediate resets or re-encoding
        # against the future reference state during the 32-step integration.
        d = y[:, :70].astype(dtype)
        s = batch["state"].astype(dtype)
        one = errors(integrate_state(s, d), batch["next_state"])
        starts = np.arange(n - 31)
        current = s[starts].copy()
        trace = []
        for k in range(32):
            current = integrate_state(current, d[starts + k])
            trace.append(errors(current, ep.state[starts + k + 1]))
        trace = np.stack(trace, axis=1)
        aggregate[name].append((one, trace))
        result[name] = {
            "one": stats(one),
            "end_32": stats(trace[:, -1]),
            "peak_1_to_32": stats(trace.reshape(-1, 6))["max"],
        }
        for start, values in enumerate(trace[:, -1]):
            writer.writerow([ep.terrain_id, name, start, start + 32, *values])
        tol = 1e-10 if dtype == np.float64 else 1e-4
        if not (np.max(one) < tol and np.max(trace) < tol):
            raise AssertionError((ep.terrain_id, name, result[name]))
    return result


def main():
    DEST.mkdir(exist_ok=True)
    b = ReplayBuffer.load(ROOT / "control_replay" / "buffer.npz")
    io = WorldModelIO()
    aggregate = {"float64": [], "float32": []}
    report = {"episodes": {}, "total_steps": len(b), "window_steps": 32}
    with (DEST / "endpoints.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["terrain_id", "precision", "start", "end", *NAMES])
        for i, e in enumerate(b.episodes):
            print(e.terrain_id, flush=True)
            report["episodes"][e.terrain_id] = audit(io, b, i, writer, aggregate)
    for name, records in aggregate.items():
        one, trace = [np.concatenate(a) for a in zip(*records)]
        report["total_windows"] = len(trace)
        report[name] = {
            "one": stats(one),
            "by_horizon": {k + 1: stats(trace[:, k]) for k in range(32)},
        }
        print(name, "one", one.max(0), "32", trace[:, -1].max(0))
    (DEST / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
