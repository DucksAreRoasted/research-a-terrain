"""Evaluate signed local return gradients in independent MuJoCo branches."""

import json
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from experiments.world_model.action_branches import OUT as RANK
from experiments.world_model.action_branches import SIGMAS, SPEC, integrate
from experiments.world_model.action_ranking import rewards
from research_a.replay.buffer import ReplayBuffer
from research_a.robots.g1 import PLAYGROUND
from research_a.simulation.walking import walking_scene
from research_a.terrains.library import config_from_id
from scripts.collect_world_model import ROOT, digest

OUT = ROOT / "gradient_check"
HORIZONS = (1, 2, 4, 8)


def run(ep):
    tid = ep.terrain_id
    with np.load(OUT / "gradient.npz") as f:
        select = f["terrain"] == tid
        grad = f["grad"][select]
        ticks = f["step"][select]
    with np.load(RANK / "episodes" / f"{tid}.npz") as f:
        np.testing.assert_array_equal(ticks, f["step"])
        zone, kind, switch = f["zone"], f["kind"], f["switch"]
        actions = f["actions"][:, 0]
    m = mujoco.MjModel.from_xml_string(
        walking_scene(PLAYGROUND, course=config_from_id(tid))
    )
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("knees_bent").id)
    d.qpos[:7] = ep.state[0, :7]
    snapshot = np.empty(mujoco.mj_stateSize(m, SPEC))
    b = mujoco.MjData(m)
    res = np.zeros((len(ticks), 4, 2, 2))
    fail = np.zeros_like(res, bool)
    previous = 0
    lo, hi = m.actuator_ctrlrange[:12].T
    for i, t in enumerate(ticks):
        for k in range(previous, t):
            integrate(m, d, ep.action[k])
        previous = t
        np.testing.assert_allclose(
            np.r_[d.qpos, d.qvel], ep.state[t], rtol=0, atol=1e-9
        )
        mujoco.mj_getState(m, d, snapshot, SPEC)
        u = actions[i, 0, :12]
        for j, h in enumerate(HORIZONS):
            v = grad[i, j]
            v = v / np.sqrt(np.mean(v**2))
            sims = np.empty((4, h, 13))
            for l, scale in enumerate((0.02, -0.02, 0.06, -0.06)):
                mujoco.mj_setState(m, b, snapshot, SPEC)
                seq = actions[i, :h].copy()
                seq[0, :12] = np.where(
                    (u >= lo) & (u <= hi), np.clip(u + scale * v, lo, hi), u
                )
                for k, act in enumerate(seq):
                    integrate(m, b, act)
                    sims[l, k] = np.r_[b.qpos[:7], b.qvel[:6]]
            val, bad, _, _ = rewards(sims[None], ep.state[t : t + 1])
            res[i, j] = val[0, :, -1].reshape(2, 2)
            fail[i, j] = bad[0, :, -1].reshape(2, 2)
    print(tid, len(ticks), flush=True)
    return {
        "terrain": np.repeat(tid, len(ticks)),
        "step": ticks,
        "zone": zone,
        "kind": kind,
        "switch": switch,
        "sim": res,
        "fail": fail,
    }


def summarize(values, tid, mask):
    _names, idx, n = np.unique(tid[mask], return_inverse=True, return_counts=True)
    keys = list(values)
    a = np.stack([np.bincount(idx, weights=values[k][mask]) / n for k in keys], axis=1)
    weights = np.random.default_rng(108).multinomial(
        len(n), np.ones(len(n)) / len(n), size=2000
    )
    ci = np.percentile(weights @ a / len(n), [2.5, 97.5], axis=0)
    return dict(
        starts=int(mask.sum()),
        episodes=len(n),
        **dict(zip(keys, a.mean(0).tolist())),
        ci95=dict(zip(keys, ci.T.tolist())),
    )


def report(d):
    with np.load(RANK / "returns.npz") as f:
        for key in ("step", "terrain", "zone", "kind", "switch"):
            np.testing.assert_array_equal(d[key], f[key])
        base = f["sim"][:, 0]
        rand = f["sim"][:, 1:17].reshape(len(base), 2, 8, 8)
        model = f["model"][:, 0]
    with np.load(OUT / "gradient.npz") as f:
        assert str(f["sha"]) == digest(RANK / "frozen_h8.pt")
        result = {
            "sha": str(f["sha"]),
            "max_fd_error": f["fd_error"].max(0).tolist(),
            "nominal_diff_p99": np.percentile(
                abs(model - f["nominal"]), 99, axis=0
            ).tolist(),
            "curve": {},
        }
    for j, h in enumerate(HORIZONS):
        result["curve"][h] = {}
        z = d["zone"]
        switch = d["switch"][:, :h].any(1)
        groups = {
            "all": np.ones(len(z), bool),
            "obstacle": z,
            "switch": z & switch,
            "steady": z & ~switch,
        }
        groups.update({k: z & (d["kind"] == k) for k in np.unique(d["kind"])})
        for i, sigma in enumerate(SIGMAS):
            pos, neg = d["sim"][:, j, i].T
            nominal = base[:, h - 1]
            random = rand[:, i, :, h - 1].mean(1)
            values = {
                "gain": pos - nominal,
                "negative": neg - nominal,
                "random": random - nominal,
                "vs_random": pos - random,
                "vs_negative": pos - neg,
                "better": pos > nominal,
                "sign": pos > neg,
                "fail": d["fail"][:, j, i, 0],
            }
            result["curve"][h][str(sigma)] = {
                k: summarize(values, d["terrain"], mask)
                for k, mask in groups.items()
                if mask.any()
            }
    primary = result["curve"][4]["0.02"]["obstacle"]
    result["passed"] = all(
        primary["ci95"][k][0] > 0 for k in ("gain", "vs_random", "vs_negative")
    )
    (OUT / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(primary, result["passed"])


def main():
    buf = ReplayBuffer.load(ROOT / "validation/buffer.npz")
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(run, buf.episodes))
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(OUT / "branches.npz", **d)
    report(d)


if __name__ == "__main__":
    main()
