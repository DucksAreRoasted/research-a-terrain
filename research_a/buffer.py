"""Map-free, episode-indexed offline G1 control transitions. No image loading."""

import json
import re
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from contact_odometry import contact_switches
from terrain_library import patch_config
from walking_trial import CONTROL_DECIMATION as D
from walking_trial import PLAYGROUND, SIM_DT, walking_scene

DT = SIM_DT * D


@lru_cache(maxsize=64)
def config(terrain_id):
    match = re.fullmatch(r"(train|validation|test)_r(\d{2})_c(\d{2})", terrain_id)
    if not match:
        raise ValueError(f"Invalid library ID {terrain_id}")
    split, row, col = match.groups()
    return patch_config(split, int(row), int(col))


def read_log(path):
    keys = (
        "patch_id",
        "course_json",
        "t",
        "control_step",
        "truth_pose",
        "q",
        "foot_load",
        "interval_joint_target",
        "initial_pose",
        "speed",
        "status",
    )
    with np.load(path, allow_pickle=False) as f:
        raw = {k: f[k] for k in keys}
    cfg = config(str(raw["patch_id"]))
    if json.loads(str(raw["course_json"])) != json.loads(json.dumps(asdict(cfg))):
        raise ValueError("Terrain ID disagrees with recorded course")
    n = len(raw["t"])
    if n <= D:
        raise ValueError("No complete control interval")
    np.testing.assert_allclose(raw["t"], np.arange(n) * SIM_DT, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(raw["control_step"], np.arange(n) // D)
    for k, shape in (
        ("truth_pose", (n, 7)),
        ("q", (n, 29)),
        ("foot_load", (n, 2)),
        ("interval_joint_target", (n - 1, 29)),
    ):
        if raw[k].shape != shape or not np.isfinite(raw[k]).all():
            raise ValueError(f"Bad {k} in {path}")
    targets = raw["interval_joint_target"]
    if np.any(
        np.any(targets[1:] != targets[:-1], axis=1) & (np.arange(1, n - 1) % D != 0)
    ):
        raise ValueError("Target changed inside one control interval")
    return raw


@dataclass
class Episode:
    terrain_id: str
    status: str
    command: np.ndarray
    state: np.ndarray  # one row per boundary, plus final partial endpoint when present
    action: np.ndarray  # joint targets, including any short tail
    contact: np.ndarray
    load: np.ndarray
    tail_steps: int

    def __len__(self):
        return len(self.action) - int(self.tail_steps > 0)

    @classmethod
    def from_log(cls, path):
        raw = read_log(path)
        terrain_id = str(raw["patch_id"])
        model = mujoco.MjModel.from_xml_string(
            walking_scene(PLAYGROUND, course=config(terrain_id))
        )
        if not np.isclose(model.opt.timestep, SIM_DT):
            raise ValueError("Wrong simulator timestep")
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.keyframe("knees_bent").id)
        data.qpos[:7] = raw["initial_pose"]
        targets = raw["interval_joint_target"]
        end = len(targets)
        indices = np.r_[np.arange(0, end, D), end]
        # qvel was not logged. Reconstruct with the collector's exact mj_forward
        # schedule and reject any trajectory which fails to reproduce its qpos.
        qpos = np.column_stack([raw["truth_pose"], raw["q"]])
        vel = np.empty((len(indices), model.nv))
        for j, i in enumerate(indices):
            if j:
                for k in range(indices[j - 1], i):
                    mujoco.mj_forward(model, data)
                    data.ctrl[:] = targets[k]
                    mujoco.mj_step(model, data)
            vel[j] = data.qvel
            if not np.allclose(data.qpos, qpos[i], atol=1e-9, rtol=0):
                raise ValueError(
                    f"Cannot reconstruct velocity at {terrain_id} tick {i}"
                )
        return cls(
            terrain_id,
            str(raw["status"]),
            np.array([float(raw["speed"]), 0.0, 0.0]),
            np.column_stack([qpos[indices], vel]),
            targets[::D].copy(),
            contact_switches(raw["foot_load"])[indices],
            raw["foot_load"][indices],
            end % D,
        )

    def get(self, step, *, include_tail=False):
        if not 0 <= step < (len(self.action) if include_tail else len(self)):
            raise IndexError(step)
        last = step == len(self.action) - 1
        return {
            "terrain_id": self.terrain_id,
            "step": step,
            "t": step * DT,
            "dt": self.tail_steps * SIM_DT if last and self.tail_steps else DT,
            "state": self.state[step],
            "next_state": self.state[step + 1],
            "action": self.action[step],
            "prev_action": self.action[step - 1]
            if step
            else np.zeros_like(self.action[0]),
            "has_prev": step > 0,
            "command": self.command,
            "contact": self.contact[step],
            "next_contact": self.contact[step + 1],
            "load": self.load[step],
            "next_load": self.load[step + 1],
            "done": last,
            "terminated": last and self.status == "lost upright posture",
            "truncated": last and self.status != "lost upright posture",
            "end_of_full_steps": step == len(self) - 1,
        }


class ReplayBuffer:
    """Fixed-duration windows never cross episode boundaries or include short tails."""

    def __init__(self, episodes):
        self.episodes = tuple(episodes)
        if not self.episodes:
            raise ValueError("Empty buffer")

    @classmethod
    def from_logs(cls, paths):
        return cls(Episode.from_log(p) for p in paths)

    def __len__(self):
        return sum(map(len, self.episodes))

    def get(self, episode_id, step, *, include_tail=False):
        if not 0 <= episode_id < len(self.episodes):
            raise IndexError(episode_id)
        return dict(
            episode_id=episode_id,
            **self.episodes[episode_id].get(step, include_tail=include_tail),
        )

    def sample(self, batch_size, horizon=1, *, rng=None):
        """Uniform over admissible starts. Returns fields shaped [B,H,...]."""
        if min(batch_size, horizon) < 1:
            raise ValueError("Expected positive batch size and horizon")
        ends = np.cumsum([max(0, len(e) - horizon + 1) for e in self.episodes])
        if not ends[-1]:
            raise ValueError("No episode fits the horizon")
        starts = np.random.default_rng(rng).integers(ends[-1], size=batch_size)
        ids = np.searchsorted(ends, starts, side="right")
        offsets = starts - np.r_[0, ends][ids]
        rows = [
            self.get(int(i), int(k) + j)
            for i, k in zip(ids, offsets)
            for j in range(horizon)
        ]
        return {
            key: np.stack([r[key] for r in rows]).reshape(
                batch_size, horizon, *np.shape(rows[0][key])
            )
            for key in rows[0]
        }

    def save(self, path):
        arrays = {
            f"{i}_{f.name}": getattr(e, f.name)
            for i, e in enumerate(self.episodes)
            for f in fields(Episode)
        }
        np.savez_compressed(path, version=1, count=len(self.episodes), dt=DT, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as f:
            if int(f["version"]) != 1 or float(f["dt"]) != DT:
                raise ValueError("Incompatible buffer")

            def read(key):
                a = f[key]
                return a.item() if a.ndim == 0 else a

            return cls(
                Episode(
                    **{
                        field.name: read(f"{i}_{field.name}")
                        for field in fields(Episode)
                    }
                )
                for i in range(int(f["count"]))
            )
