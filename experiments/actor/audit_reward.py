"""Reconstruct 500 Hz contacts and decompose the original closed-loop reward."""

import json
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from experiments.actor.prepare import OUT
from experiments.world_model.action_branches import CFG
from experiments.world_model.action_ranking import rewards
from research_a.perception.observations import SOLE_GRID
from research_a.replay.fpm import touchdowns
from research_a.robots.g1 import FEET_NAMES, PLAYGROUND
from research_a.simulation.walking import foot_loads, walking_scene
from research_a.terrain_query.truth import surface
from research_a.terrains.library import config_from_id

NEW = OUT.parent / "actor_reward_v2"


def terminal_score(total, n, failed, lost):
    """Count a sub-control failure once, as a final partial interval."""
    missing = int(lost and not failed)
    return (total + missing * CFG["failure_penalty"]) / (n + missing)


def replay(arg):
    folder, row = arg
    tid = row["tid"]
    with np.load(folder / "runs" / f"{row['mode']}_{tid}.npz") as f:
        states, actions = f["states"], f["actions"]
    m = mujoco.MjModel.from_xml_string(
        walking_scene(PLAYGROUND, course=config_from_id(tid))
    )
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("knees_bent").id)
    d.qpos[:2] = 0
    d.qpos[3:7] = [1, 0, 0, 0]
    initial = d.qpos[:7].copy()
    feet = {m.geom(name).id: i for i, name in enumerate(FEET_NAMES)}
    ground = set(np.flatnonzero(m.geom_bodyid == 0))
    n = round(row["duration"] / 0.002)
    loads, centers, dirs = np.empty((n, 2)), np.empty((n, 2, 2)), np.empty((n, 2, 2))
    for i in range(n):
        mujoco.mj_forward(m, d)
        loads[i] = foot_loads(m, d, feet, ground)
        centers[i] = d.geom_xpos[list(feet), :2]
        dirs[i] = d.geom_xmat[list(feet), :6:3]
        d.ctrl[:] = actions[i // 10]
        mujoco.mj_step(m, d)
    np.testing.assert_allclose(d.qpos[0], row["x"], rtol=0, atol=1e-8)
    hits = sorted((int(t), k) for k, ts in enumerate(touchdowns(loads)) for t in ts)
    events = []
    if hits:
        t, k = np.array(hits).T
        a = dirs[t, k]
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        axes = np.stack([a, a[:, ::-1] * [-1, 1]], 1)
        sole = SOLE_GRID.reshape(-1, 2)
        xy = np.vstack([sole, sole + 0.04 * np.sign(sole)]) @ axes + centers[t, k, None]
        z = surface(tid).sample(xy)
        good = abs(z - z[:, 7:8]) <= 0.04
        safe = good[:, :15].mean(1)
        margin = good[:, 15:].mean(1)
        events = [
            dict(tick=int(i), side=int(j), support=float(s), edge_risk=float(1 - mg))
            for (i, j), s, mg in zip(hits, safe, margin)
        ]
    total, failed, _, comp = rewards(states[None, None], initial[None])
    np.testing.assert_allclose(total[0, 0, -1], row["score"])
    weighted = comp[0, 0] * CFG["weights"]
    weighted[failed[0, 0]] = 0
    corrected = terminal_score(
        row["score"], len(states), failed.any(), row["status"] == "lost"
    )
    progress = np.clip(np.diff(states[:, 0], prepend=initial[0]) / 0.011, -1.6, 1.6)
    dense = (0.65 * weighted.sum(1) + 0.35 * progress)[~failed[0, 0]].sum()
    penalty = sum(1.5 * (1 - e["support"]) + 0.75 * e["edge_risk"] for e in events)
    actual = (dense - penalty - 2 * (row["status"] == "lost")) / len(actions)
    return dict(
        row,
        corrected_legacy=corrected,
        task_per_step=actual,
        parts=weighted.mean(0).tolist(),
        failure_samples=int(failed.sum()),
        steps=len(states),
        saturated=float((comp[0, 0, :, 3] >= 1).mean()),
        events=events,
    )


def audit(folder):
    rows = json.loads((folder / "closed_loop.json").read_text())
    with ProcessPoolExecutor(12) as pool:
        data = list(pool.map(replay, [(folder, r) for r in rows]))
    stats = {}
    for mode in ("base", "actor", "masked"):
        a = [r for r in data if r["mode"] == mode]
        lost = [r for r in a if r["status"] == "lost"]
        passed = [r for r in a if r["status"] == "passed"]
        threshold = float(np.median([r["mean_reward"] for r in passed]))
        last = [r["events"][-1]["support"] for r in lost if r["events"]]
        stats[mode] = dict(
            corrected_legacy=np.mean([r["corrected_legacy"] for r in a]),
            task_per_step=np.mean([r["task_per_step"] for r in a]),
            support=np.mean(
                [np.mean([e["support"] for e in r["events"]]) for r in a if r["events"]]
            ),
            edge_risk=np.mean(
                [
                    np.mean([e["edge_risk"] for e in r["events"]])
                    for r in a
                    if r["events"]
                ]
            ),
            parts=np.mean([r["parts"] for r in a], 0).tolist(),
            saturated=np.mean([r["saturated"] for r in a]),
            lost=len(lost),
            failure_samples=sum(r["failure_samples"] for r in lost),
            pass_median=threshold,
            lost_above_pass_median=sum(r["mean_reward"] >= threshold for r in lost),
            lost_with_event=len(last),
            last_partial=sum(x < 1 for x in last),
            last_low=sum(x < 0.8 for x in last),
        )
    base = {r["tid"]: r for r in data if r["mode"] == "base"}
    improved = [
        r
        for r in data
        if r["mode"] == "actor" and r["mean_reward"] > base[r["tid"]]["mean_reward"]
    ]
    stats["improved"] = dict(
        n=len(improved),
        lost=sum(r["status"] == "lost" for r in improved),
        shorter=sum(r["x"] < base[r["tid"]]["x"] - 0.01 for r in improved),
        pass_to_lost=[
            r["tid"]
            for r in improved
            if r["status"] == "lost" and base[r["tid"]]["status"] == "passed"
        ],
    )
    NEW.mkdir(exist_ok=True)
    (NEW / f"audit_{folder.name}.json").write_text(
        json.dumps(dict(summary=stats, runs=data), indent=2, allow_nan=False)
    )
    print(stats)


if __name__ == "__main__":
    import sys

    audit(NEW if "--v2" in sys.argv else OUT)
