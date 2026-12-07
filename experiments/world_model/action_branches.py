"""Replay full integration states and evaluate paired local action branches."""

import json
import shutil
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from research_a.replay.buffer import ReplayBuffer
from research_a.robots.g1 import CONTROL_DECIMATION, PLAYGROUND
from research_a.simulation.walking import walking_scene
from research_a.terrains.library import config_from_id
from scripts.collect_world_model import ROOT, digest

OUT = ROOT / "action_ranking"
H = 8
SEED = 108
SIGMAS = (0.02, 0.06)
DIRECTIONS = 4
K = 1 + 2 * len(SIGMAS) * DIRECTIONS
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
CFG = {
    "seed": SEED,
    "horizon": H,
    "samples_per_episode": {"obstacle": 24, "other": 8},
    "directions": DIRECTIONS,
    "leg_rms_rad": SIGMAS,
    "modes": ["pulse", "sustained"],
    "control_dt": 0.02,
    "gamma": 1.0,
    "velocity_scale": 0.5,
    "yaw_scale": 1.5,
    "tilt_scale": 0.3,
    "weights": [0.5, 0.1, 0.3, 0.1],
    "failure_penalty": -1.0,
    "primary": "obstacle, pulse, 4 steps, within-start Spearman; equal episode weighting",
    "simulator": mujoco.__version__,
}


def candidates(actions, limits, rng):
    """Nominal, then antithetic directions at each RMS. Preserve saturated channels."""
    direction = rng.standard_normal((DIRECTIONS, 12))
    direction /= np.sqrt((direction**2).mean(1, keepdims=True))
    signed = np.stack([direction, -direction], axis=1).reshape(-1, 12)
    offsets = np.concatenate([signed * s for s in SIGMAS])
    a = np.broadcast_to(actions, (2 * K - 1, H, 29)).copy()
    lo, hi = limits[:12].T
    current = actions[:, :12]
    valid = (current >= lo) & (current <= hi)
    changed = np.where(valid, np.clip(current + offsets[:, None], lo, hi), current)
    a[1:K, 0, :12] = changed[:, 0]
    a[K:, :, :12] = changed
    return a


def starts(ep, mask, rng):
    valid = ~np.lib.stride_tricks.sliding_window_view(
        mask[ep.terrain_id + "_shared_train"], H
    ).any(1)
    zone = mask[ep.terrain_id + "_obstacle"][: len(valid)]
    selected = []
    for flag, count in ((True, 24), (False, 8)):
        idx = np.flatnonzero(valid & (zone == flag))
        selected.extend(rng.choice(idx, min(count, len(idx)), replace=False))
    idx = np.sort(selected).astype(int)
    return idx, zone[idx]


def integrate(m, d, target):
    for _ in range(CONTROL_DECIMATION):
        mujoco.mj_forward(m, d)
        d.ctrl[:] = target
        mujoco.mj_step(m, d)


def simulate(ep):
    tid = ep.terrain_id
    cfg = config_from_id(tid)
    rng = np.random.default_rng([SEED, cfg.seed])
    with np.load(ROOT / "validation/quality_masks.npz") as mask:
        ticks, zone = starts(ep, mask, rng)
    m = mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND, course=cfg))
    assert np.array_equal(m.actuator_trnid[:12, 0], np.arange(1, 13))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("knees_bent").id)
    d.qpos[:7] = ep.state[0, :7]
    snapshot = np.empty(mujoco.mj_stateSize(m, SPEC))
    branch = mujoco.MjData(m)
    outputs = []
    previous = 0
    for i in ticks:
        for j in range(previous, i):
            integrate(m, d, ep.action[j])
        previous = i
        np.testing.assert_allclose(
            np.r_[d.qpos, d.qvel], ep.state[i], atol=1e-9, rtol=0
        )
        mujoco.mj_getState(m, d, snapshot, SPEC)
        actions = candidates(ep.action[i : i + H], m.actuator_ctrlrange, rng)
        states = np.empty((len(actions), H, 13))
        max_error = 0.0
        for a, seq in enumerate(actions):
            mujoco.mj_setState(m, branch, snapshot, SPEC)
            for j, ctrl in enumerate(seq):
                integrate(m, branch, ctrl)
                states[a, j, :7] = branch.qpos[:7]
                states[a, j, 7:] = branch.qvel[:6]
                if a == 0:
                    max_error = max(
                        max_error,
                        float(
                            np.max(
                                np.abs(
                                    np.r_[branch.qpos, branch.qvel]
                                    - ep.state[i + j + 1]
                                )
                            )
                        ),
                    )
        if max_error > 1e-9 or not np.isfinite(states).all():
            raise ValueError((tid, i, max_error))
        contacts = ep.contact[i : i + H + 1]
        outputs.append(
            {
                "actions": actions,
                "sim": states,
                "initial": ep.state[i],
                "prev": ep.action[i - 1] if i else m.keyframe("knees_bent").ctrl,
                "switch": np.any(contacts[1:] != contacts[:-1], axis=1),
                "replay_error": max_error,
            }
        )
    path = OUT / "episodes" / f"{tid}.npz"
    np.savez_compressed(
        path,
        step=ticks,
        zone=zone,
        terrain=np.repeat(tid, len(ticks)),
        kind=np.repeat(cfg.kind, len(ticks)),
        **{k: np.stack([o[k] for o in outputs]) for k in outputs[0]},
    )
    print(tid, len(ticks), int(zone.sum()), flush=True)


def main():
    source = ROOT / "multistep/h8.pt"
    sha = json.loads((ROOT / "multistep/training.json").read_text())["stages"][-1][
        "sha256"
    ]
    frozen = OUT / "frozen_h8.pt"
    (OUT / "episodes").mkdir(parents=True, exist_ok=True)
    if not frozen.exists():
        shutil.copyfile(source, frozen)
    if digest(source) != sha or digest(frozen) != sha:
        raise ValueError("Unexpected checkpoint")
    directory = ROOT / "validation"
    buf = directory / "buffer.npz"
    if (
        digest(buf)
        != json.loads((ROOT / "audit.json").read_text())["validation"]["buffer_sha256"]
    ):
        raise ValueError("Validation data changed")
    episodes = ReplayBuffer.load(buf).episodes
    assert len(episodes) == 60 and all(
        e.terrain_id.startswith("validation_") for e in episodes
    )
    manifest = {
        "config": CFG,
        "checkpoint_sha256": sha,
        "validation_sha256": digest(buf),
        "masks_sha256": digest(directory / "quality_masks.npz"),
        "episodes": [e.terrain_id for e in episodes],
    }
    (OUT / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(simulate, episodes))


if __name__ == "__main__":
    main()
