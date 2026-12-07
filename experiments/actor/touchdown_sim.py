"""Branch identical integration states. Redetect contact at 500 Hz for every action."""

import json
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from experiments.actor.touchdown_probe import OUT, H, episodes, path, quality, robot
from experiments.world_model.action_branches import SPEC, integrate
from research_a.perception.odometry import contact_switches
from research_a.replay.fpm import touchdowns
from research_a.simulation.walking import foot_loads
from scripts.collect_world_model import digest


def trial(args):
    ep, jobs = args
    tid = ep.terrain_id
    m, d, geom = robot(tid)
    ground = set(np.flatnonzero(m.geom_bodyid == 0))
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("knees_bent").id)
    d.qpos[:7] = ep.state[0, :7]
    snap = np.empty(mujoco.mj_stateSize(m, SPEC))
    branch = mujoco.MjData(m)
    with np.load(path(tid)) as f:
        loads = f["foot_load"]
    switches = contact_switches(loads)
    last = 0
    data = []
    for start, i, h, r, actions in sorted(jobs, key=lambda x: x[0]):
        for j in range(last, start):
            integrate(m, d, ep.action[j])
        last = start
        np.testing.assert_allclose(
            np.r_[d.qpos, d.qvel], ep.state[start], atol=1e-9, rtol=0
        )
        mujoco.mj_getState(m, d, snap, SPEC)
        k = r["side"]
        g = list(geom)[k]
        prefix = np.where(switches[max(0, start * 10 - 60) : start * 10], 50.0, 0.0)
        n = (h + 5) * 10
        for a, delta in enumerate(actions):
            mujoco.mj_setState(m, branch, snap, SPEC)
            seq = ep.action[start : start + h + 5].copy()
            seq[:h, :12] += delta
            obs = np.empty((n, 2))
            centers = np.empty((n, 2))
            axes = np.empty((n, 2))
            lost = False
            for j in range(n):
                mujoco.mj_forward(m, branch)
                if branch.qpos[2] < 0.5 or branch.body("pelvis").xmat[8] < 0.65:
                    lost = True
                    obs = obs[:j]
                    break
                obs[j] = foot_loads(m, branch, geom, ground)
                centers[j] = branch.geom_xpos[g, :2]
                axes[j] = branch.geom_xmat[g, :6:3]
                branch.ctrl[:] = seq[j // 10]
                mujoco.mj_step(m, branch)
            hits = touchdowns(np.vstack([prefix, obs]))[k] - len(prefix)
            hits = hits[hits > 0]
            tick = int(hits[0] + 10 * start) if len(hits) else -1
            ok = bool(len(hits) and abs(tick - r["tick"]) <= 30)
            loc = centers[hits[0]] if ok else np.zeros(2)
            axis = axes[hits[0]] if ok else np.array([1.0, 0.0])
            if a == 0:
                assert ok and tick == r["tick"], (tid, tick, r)
                np.testing.assert_allclose(loc, r["xy"], atol=1e-8, rtol=0)
            data.append((i, h, a, tick, ok, lost, loc, axis))
    scores = quality(
        tid, np.stack([v[6] for v in data]), np.stack([v[7] for v in data])
    )
    return [
        (i, h, a, [tick, ok, lost, *loc, *(q * ok)])
        for (i, h, a, tick, ok, lost, loc, _), q in zip(data, scores)
    ]


def main():
    rows = json.loads((OUT / "selection.json").read_text())["events"]
    with np.load(OUT / "predictions.npz") as f:
        assert str(f["selection"]) == digest(OUT / "selection.json")
        offsets = {h: f[f"delta{h}"] for h in H}
    jobs = {}
    for i, r in enumerate(rows):
        for h in H:
            jobs.setdefault(r["tid"], []).append(
                ((r["tick"] + 9) // 10 - h, i, h, r, offsets[h][i])
            )
    results = {str(h): np.full((len(rows), 5, 7), np.nan) for h in H}
    work = [(e, jobs[e.terrain_id]) for e in episodes() if e.terrain_id in jobs]
    with ProcessPoolExecutor(12) as pool:
        for j, batch in enumerate(pool.map(trial, work)):
            for i, h, a, v in batch:
                results[str(h)][i, a] = v
            if j % 20 == 0:
                print(j, len(work), flush=True)
    for v in results.values():
        assert np.isfinite(v).all()
        np.testing.assert_allclose(v[:, 0, 5:], [r["quality"] for r in rows])
    np.savez_compressed(
        OUT / "sim.npz", predictions=digest(OUT / "predictions.npz"), **results
    )


if __name__ == "__main__":
    main()
