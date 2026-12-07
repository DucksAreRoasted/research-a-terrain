"""Select common near-edge FPM events, then replay counterfactual foot contacts."""

import json
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from research_a.perception.observations import SOLE_GRID
from research_a.replay.buffer import ReplayBuffer
from research_a.replay.fpm import labels
from research_a.robots.g1 import FEET_NAMES, PLAYGROUND
from research_a.simulation.walking import walking_scene
from research_a.terrain_query.truth import surface
from research_a.terrains.library import config_from_id
from scripts.collect_world_model import ROOT, digest

OUT = ROOT / "touchdown_probe"
H = (2, 4, 8)
SOLE = SOLE_GRID.reshape(-1, 2)
GRID = np.vstack([SOLE, SOLE + 0.04 * np.sign(SOLE)])


def path(tid):
    return ROOT / "train/logs" / f"g1_walk_0deg_{tid}.npz"


def robot(tid):
    m = mujoco.MjModel.from_xml_string(
        walking_scene(PLAYGROUND, course=config_from_id(tid))
    )
    return (
        m,
        mujoco.MjData(m),
        {m.geom(name).id: k for k, name in enumerate(FEET_NAMES)},
    )


def quality(tid, xy, axis):
    a = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    basis = np.stack([a, a[..., ::-1] * [-1, 1]], -2)
    z = surface(tid).sample(GRID @ basis + xy[..., None, :])
    good = abs(z - z[..., 7:8]) <= 0.04
    return np.stack([good[..., :15].mean(-1), good[..., 15:].mean(-1)], -1)


def select(rec):
    tid = rec["id"]
    assert digest(path(tid)) == rec["log_sha256"]
    with np.load(path(tid)) as f:
        feet, pose, q, loads = [
            f[k] for k in ("foot_center_world", "truth_pose", "q", "foot_load")
        ]
    a = labels(loads, pose, feet, terminated=False)
    with np.load(ROOT / "train/quality_masks.npz") as masks:
        bad = masks[tid + "_shared_train"]
    m, d, geom = robot(tid)
    candidates = []
    for k, key in enumerate(("left", "right")):
        for tick in a[key]:
            end = int((tick + 9) // 10)
            if end <= 8 or end + 5 > rec["full_steps"] or bad[end - 8 : end + 5].any():
                continue
            if not all(
                a["valid"][end - h, k] and a["next_tick"][end - h, k] == tick for h in H
            ):
                continue
            d.qpos[:] = np.r_[pose[tick], q[tick]]
            mujoco.mj_kinematics(m, d)
            g = list(geom)[k]
            np.testing.assert_allclose(d.geom_xpos[g], feet[tick, k], atol=1e-7)
            candidates.append(
                (int(tick), k, feet[tick, k, :2], d.geom_xmat[g, :6:3].copy())
            )
    if not candidates:
        return [], 0
    t, k, xy, axis = map(np.array, zip(*candidates))
    scores = quality(tid, xy, axis)
    return [
        dict(
            tid=tid,
            tick=int(t[i]),
            side=int(k[i]),
            xy=xy[i].tolist(),
            quality=scores[i].tolist(),
            kind=config_from_id(tid).kind,
        )
        for i in np.flatnonzero((scores < 1).any(1))
    ], len(t)


def episodes():
    src = ROOT / "train/buffer.npz"
    assert (
        digest(src)
        == json.loads((ROOT / "audit.json").read_text())["train"]["buffer_sha256"]
    )
    return ReplayBuffer.load(src).episodes


def screen():
    OUT.mkdir(exist_ok=True)
    rec = json.loads((ROOT / "audit.json").read_text())["train"]["records"]
    with ProcessPoolExecutor(12) as pool:
        pairs = list(pool.map(select, rec))
    rows = [r for a, _ in pairs for r in a]
    print(len(rows), sum(n for _, n in pairs), len(set(r["tid"] for r in rows)))
    (OUT / "selection.json").write_text(
        json.dumps(dict(eligible=sum(n for _, n in pairs), events=rows), indent=2)
    )


if __name__ == "__main__":
    screen()
