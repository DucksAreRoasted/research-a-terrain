"""Build, serialize and independently audit G1 replay against controller and MJCF."""

import csv
import json

import mujoco
import numpy as np

from research_a.perception.odometry import contact_switches
from research_a.replay.buffer import ReplayBuffer, read_log
from research_a.replay.snapshots import OUT, ROOT
from research_a.robots.g1 import CONTROL_DECIMATION as D
from research_a.robots.g1 import FEET_NAMES, PLAYGROUND, SIM_DT
from research_a.simulation.walking import WalkController, foot_loads, walking_scene
from research_a.terrain_query.truth import TerrainQuery
from research_a.terrains.library import config_from_id

DEST = OUT / "control_replay"


def audit(buffer, eid, path, query, writer):
    ep = buffer.episodes[eid]
    log = read_log(path)
    cfg = config_from_id(ep.terrain_id)
    model = mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND, course=cfg))
    data = mujoco.MjData(model)
    key = model.keyframe("knees_bent")
    mujoco.mj_resetDataKeyframe(model, data, key.id)
    data.qpos[:7] = log["initial_pose"]
    controller = WalkController(
        PLAYGROUND / "experimental/sim2sim/onnx/g1_policy.onnx",
        key.qpos[7:],
        float(log["speed"]),
    )
    feet = {model.geom(name).id: i for i, name in enumerate(FEET_NAMES)}
    terrain = set(np.flatnonzero(model.geom_bodyid == 0))
    qpos = np.column_stack([log["truth_pose"], log["q"]])
    loads = np.empty_like(log["foot_load"])
    positions = np.empty_like(qpos)
    controller_targets = []
    # No state resets after t=0. Compare ONNX output before applying stored targets.
    for i in range(len(qpos)):
        mujoco.mj_forward(model, data)
        positions[i] = data.qpos
        if i % D == 0 or i == len(qpos) - 1:
            np.testing.assert_allclose(
                ep.state[(i + D - 1) // D, 36:], data.qvel, atol=1e-9, rtol=0
            )
        loads[i] = foot_loads(model, data, feet, terrain)
        if i == len(qpos) - 1:
            break
        if i % D == 0:
            controller.apply(data)
            controller_targets.append(data.ctrl.copy())
            data.ctrl[:] = ep.action[i // D]
        mujoco.mj_step(model, data)
    controller_targets = np.array(controller_targets)
    np.testing.assert_allclose(controller_targets, ep.action, atol=1e-7, rtol=0)
    np.testing.assert_allclose(positions, qpos, atol=1e-9, rtol=0)
    np.testing.assert_allclose(loads, log["foot_load"], atol=1e-7, rtol=0)
    switches = contact_switches(loads)
    idx = np.arange(len(ep)) * D
    batch = query.query(ep.terrain_id, ep.state[: len(ep)])
    with np.load(path) as raw:
        np.testing.assert_allclose(
            batch["foot_centers_world"],
            raw["foot_center_world"][idx],
            rtol=0,
            atol=1e-10,
        )
    for k in range(len(ep.action)):
        row = buffer.get(eid, k, include_tail=True)
        a, b = k * D, min((k + 1) * D, len(qpos) - 1)
        np.testing.assert_allclose(
            [row["t"], row["dt"]],
            [log["t"][a], log["t"][b] - log["t"][a]],
            atol=1e-9,
            rtol=0,
        )
        np.testing.assert_array_equal(row["state"][:36], qpos[a])
        np.testing.assert_array_equal(row["next_state"][:36], qpos[b])
        np.testing.assert_array_equal(row["action"], log["interval_joint_target"][a])
        np.testing.assert_array_equal(row["command"], controller.command)
        np.testing.assert_array_equal(
            [row["contact"], row["next_contact"]], switches[[a, b]]
        )
        np.testing.assert_array_equal(
            [row["load"], row["next_load"]], log["foot_load"][[a, b]]
        )
        if row["has_prev"] != (k > 0) or row["done"] != (b == len(qpos) - 1):
            raise AssertionError("Incorrect boundary flags")
        if k:
            np.testing.assert_array_equal(
                row["prev_action"], log["interval_joint_target"][a - 1]
            )
        writer.writerow(
            [
                ep.terrain_id,
                k,
                a,
                b,
                round(row["dt"] * 1000),
                int(row["done"]),
                int(row["has_prev"]),
                *map(int, row["contact"]),
                *map(int, row["next_contact"]),
                float(abs(row["action"] - controller_targets[k]).max()),
                float(abs(positions[b] - qpos[b]).max()),
            ]
        )
    # Independent static XML with no robot in the ray path.
    split = ep.terrain_id.split("_")[0]
    xml = ROOT / "terrain_library" / split / f"{ep.terrain_id}.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    origin = np.array([0.0, 0.0, 5.0])
    down = np.array([0.0, 0.0, -1.0])
    gid = np.empty(1, np.int32)
    ref = np.full(batch["height"].shape, np.nan)
    for j, point in enumerate(batch["xy_world"].reshape(-1, 2)):
        origin[:2] = point
        dist = mujoco.mj_ray(m, d, origin, down, None, True, -1, gid)
        if dist >= 0:
            ref.flat[j] = 5.0 - dist
    ref -= qpos[idx, 2, None]
    valid = np.isfinite(ref)
    delta = np.abs(batch["height"] - ref)
    mismatch = int((valid != batch["valid"]).sum())
    print(
        cfg.kind,
        "mask mismatch",
        mismatch,
        "max height err",
        np.nanmax(delta),
        flush=True,
    )
    np.testing.assert_array_equal(valid, batch["valid"])
    np.testing.assert_allclose(batch["height"], ref, equal_nan=True, atol=1e-5, rtol=0)
    return {
        "kind": cfg.kind,
        "id": ep.terrain_id,
        "full_steps": len(ep),
        "tail_ms": round(ep.tail_steps * SIM_DT * 1000),
        "status": ep.status,
        "physics_intervals": len(qpos) - 1,
        "max_pelvis_xyz_m": float(abs(positions[:, :3] - qpos[:, :3]).max()),
        "max_quat_component": float(abs(positions[:, 3:7] - qpos[:, 3:7]).max()),
        "max_joint_rad": float(abs(positions[:, 7:] - qpos[:, 7:]).max()),
        "max_load_N": float(abs(loads - log["foot_load"]).max()),
        "contact_changes": int(np.count_nonzero(np.diff(switches, axis=0))),
        "max_action_rad": float(abs(controller_targets - ep.action).max()),
        "shifted_action_mae_rad": float(
            abs(controller_targets[1 : len(ep)] - ep.action[: len(ep) - 1]).mean()
        ),
        "terrain_points": ref.size,
        "void": int((~valid).sum()),
        "mask_mismatch": mismatch,
        "max_height_error_m": float(np.nanmax(delta)),
    }


def main():
    paths = sorted((OUT / "logs").glob("g1_walk_*_r09_c??.npz"))
    if len(paths) != 6:
        raise ValueError("Expected six G1 logs")
    DEST.mkdir(exist_ok=True)
    file = DEST / "buffer.npz"
    ReplayBuffer.from_logs(paths).save(file)
    buffer = ReplayBuffer.load(file)
    query = TerrainQuery()
    with (DEST / "steps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "terrain_id",
                "step",
                "tick_start",
                "tick_end",
                "dt_ms",
                "done",
                "has_prev",
                "left",
                "right",
                "next_left",
                "next_right",
                "max_target_err_rad",
                "max_qpos_err",
            ]
        )
        results = [audit(buffer, i, p, query, writer) for i, p in enumerate(paths)]
    sample = buffer.sample(1024, 32, rng=19)
    np.testing.assert_array_equal(np.diff(sample["step"], axis=1), 1)
    np.testing.assert_array_equal(np.diff(sample["episode_id"], axis=1), 0)
    np.testing.assert_array_equal(sample["next_state"][:, :-1], sample["state"][:, 1:])
    np.testing.assert_array_equal(
        sample["action"][:, :-1], sample["prev_action"][:, 1:]
    )
    report = {
        "mujoco": mujoco.__version__,
        "full_transitions": len(buffer),
        "windows_32": 1024,
        "compressed_bytes": file.stat().st_size,
        "episodes": results,
    }
    (DEST / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(file, len(buffer), file.stat().st_size)


if __name__ == "__main__":
    main()
