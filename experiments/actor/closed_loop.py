"""Paired full-course closed-loop test with online depth and streaming odometry."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
import torch

from experiments.actor.prepare import OUT, snapshot
from experiments.world_model.action_ranking import rewards
from research_a.models.fixed_actor import (
    POLICY,
    Controller,
    FixedActor,
    action,
    observe,
)
from research_a.models.rollout import Geometry, heading, unpack
from research_a.models.world_model import WorldModelIO
from research_a.perception.odometry import pose_stream
from research_a.perception.short_map import ShortTerrainMap
from research_a.robots.g1 import FEET_NAMES, PLAYGROUND
from research_a.simulation.sensors import MujocoCamera, camera_rays
from research_a.simulation.walking import foot_loads, walking_scene
from research_a.terrains.library import config_from_id
from scripts.collect_world_model import ROOT, digest


@torch.inference_mode()
def trial(arg):
    tid, mode, *folders = arg
    out = folders[0] if folders else OUT
    cfg = config_from_id(tid)
    rays = camera_rays()
    cam = MujocoCamera(walking_scene(PLAYGROUND, course=cfg), rays)
    m, d = cam.model, cam.data
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("knees_bent").id)
    d.qpos[:2] = 0.0
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    init = d.qpos[:7].copy()
    last_pose, last_q = init, d.qpos[7:].copy()
    stream = pose_stream(m, init)
    next(stream)
    switches = np.zeros(2, bool)
    feet = {m.geom(name).id: i for i, name in enumerate(FEET_NAMES)}
    ground = set(np.flatnonzero(m.geom_bodyid == 0))
    mem = ShortTerrainMap(100)
    ctrl = Controller(m)
    actor = None
    if mode != "base":
        actor = FixedActor().eval()
        ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
        actor.load_state_dict(ckpt["actor"])
        geo = Geometry(WorldModelIO().terrain, [tid], "cpu")
    prev = ctrl.neutral[None]
    states = []
    actions = []
    status = "timeout"
    for i in range(round(16 / 0.55 / 0.002) + 1):
        mujoco.mj_forward(m, d)
        if i and i % 10 == 0:
            states.append(np.r_[d.qpos[:7], d.qvel[:6]])
        if d.qpos[2] < 0.5 or d.body("pelvis").xmat[8] < 0.65:
            status = "lost"
            break
        if d.qpos[0] > 6.95:
            status = "passed"
            break
        load = foot_loads(m, d, feet, ground)
        switches = np.where(switches, load > 10.0, load >= 35.0)
        q = d.qpos[7:].copy()
        gyro = d.sensor("gyro_pelvis").data
        pose = stream.send(
            (d.time, q, gyro, d.sensor("accelerometer_pelvis").data, switches)
        )
        if i % 10 == 0:
            step = i // 10
            vel = (pose[:3] - last_pose[:3]) / 0.002 if i else np.zeros(3)
            dq = (q - last_q) / 0.002 if i else np.zeros(29)
            s = unpack(
                torch.tensor(np.r_[pose, q, vel, gyro, dq][None], dtype=torch.float32)
            )
            obs = ctrl.proprio(s, prev, torch.tensor([step]))
            feat = None
            if mode == "proprio":
                feat = torch.zeros((1, 261, 4))
            elif actor is not None:
                if step % 5 == 0:
                    layers = snapshot(
                        mem, pose, cam.capture_current().astype("f"), rays, d.time, step
                    )
                    maps = torch.from_numpy(layers[None])
                    anchor = s[0], heading(s[1])[:, :2, :2]
                feat = observe(geo, ctrl, s, anchor, maps, step % 5)
                if mode == "masked":
                    feat.zero_()
            prev = action(ctrl, actor, obs, feat)
            d.ctrl[:] = prev.numpy()[0]
            actions.append(d.ctrl.copy())
        last_pose, last_q = pose, q
        mujoco.mj_step(m, d)
    states = np.stack(states)
    score = rewards(states[None, None], init[None])[0][0, 0, -1]
    np.savez_compressed(
        out / "runs" / f"{mode}_{tid}.npz", states=states, actions=actions
    )
    row = {
        "tid": tid,
        "mode": mode,
        "kind": cfg.kind,
        "status": status,
        "x": float(d.qpos[0]),
        "duration": float(d.time),
        "speed": float(d.qpos[0] / d.time),
        "score": float(score),
        "mean_reward": float(score / len(states)),
    }
    print(tid, mode, status, round(row["x"], 3), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true")
    parser.add_argument("--proprio", action="store_true")
    args = parser.parse_args()
    v2 = args.v2
    out = OUT.parent / "actor_reward_v2" if v2 else OUT
    if args.proprio:
        out = ROOT / "actor_proprio_v2"
    modes = ("proprio",) if args.proprio else ("base", "actor", "masked")
    torch.set_num_threads(1)
    log = json.loads((out / "training.json").read_text())
    assert digest(out / "best.pt") == log["sha256"] and digest(POLICY) == log["policy"]
    (out / "runs").mkdir(exist_ok=True)
    ids = [
        r["id"]
        for r in json.loads((ROOT / "audit.json").read_text())["validation"]["records"]
    ]
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(trial, [(i, m, out) for i in ids for m in modes]))
    (out / "closed_loop.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
