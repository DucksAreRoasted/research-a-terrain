"""Research A G1 dynamics I/O. Physical units, batch prefixes (...), no training."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

from research_a.robots.g1 import CONTROL_DT as DT
from research_a.terrain_query.truth import TerrainQuery

INPUT_DIM, OUTPUT_DIM, DELTA_DIM = 264, 72, 70


def _array(x, width):
    x = np.asarray(x)
    if x.shape[-1:] != (width,) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite (...,{width})")
    return x.astype(np.float32 if x.dtype == np.float32 else np.float64, copy=False)


def _rot(s):
    return (
        Rotation.from_quat(s[..., 3:7].reshape(-1, 4), scalar_first=True)
        .as_matrix()
        .reshape(*s.shape[:-1], 3, 3)
    )


def _yaw(r):
    if np.any(np.linalg.norm(r[..., :2, 0], axis=-1) < 1e-8):
        raise ValueError("Heading undefined for vertical pelvis forward axis")
    a = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    return Rotation.from_euler("z", a.reshape(-1, 1)).as_matrix().reshape(r.shape)


def _T(r):
    return r.swapaxes(-1, -2)


def _mv(r, x):
    return (r @ x[..., None])[..., 0]


def encode_state(state):
    """70: tilt columns, body v, body omega, joint positions and velocities."""
    s = _array(state, 71)
    r = _rot(s)
    tilt = _T(_yaw(r)) @ r
    return np.concatenate(
        [
            tilt[..., 0],
            tilt[..., 1],
            _mv(_T(r), s[..., 36:39]),
            s[..., 39:42],
            s[..., 7:36],
            s[..., 42:71],
        ],
        -1,
    ).astype(s.dtype)


def compute_state_delta(state, next_state):
    """dp in heading axes, dtheta and both velocity increments in the old body."""
    s, n = _array(state, 71), _array(next_state, 71)
    if s.shape != n.shape:
        raise ValueError("State shapes differ")
    r, r1 = _rot(s), _rot(n)
    rel = _T(r) @ r1
    rotvec = (
        Rotation.from_matrix(rel.reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(s.shape[:-1] + (3,))
    )
    # MuJoCo free joint stores world linear velocity but body angular velocity.
    return np.concatenate(
        [
            _mv(_T(_yaw(r)), n[..., :3] - s[..., :3]),
            rotvec,
            _mv(_T(r), n[..., 36:39] - s[..., 36:39]),
            _mv(rel, n[..., 39:42]) - s[..., 39:42],
            n[..., 7:36] - s[..., 7:36],
            n[..., 42:] - s[..., 42:],
        ],
        -1,
    ).astype(s.dtype)


def integrate_state(state, delta):
    """Apply one physical increment, returning qpos[36] and qvel[35]."""
    s, d = _array(state, 71), _array(delta, DELTA_DIM)
    if s.shape[:-1] != d.shape[:-1]:
        raise ValueError("State and increment batch shapes differ")
    r = _rot(s)
    rel = Rotation.from_rotvec(d[..., 3:6].reshape(-1, 3)).as_matrix().reshape(r.shape)
    q = (
        Rotation.from_matrix((r @ rel).reshape(-1, 3, 3))
        .as_quat(scalar_first=True)
        .reshape(s.shape[:-1] + (4,))
    )
    q = np.where((q * s[..., 3:7]).sum(-1, keepdims=True) < 0, -q, q)
    return np.concatenate(
        [
            s[..., :3] + _mv(_yaw(r), d[..., :3]),
            q,
            s[..., 7:36] + d[..., 12:41],
            s[..., 36:39] + _mv(r, d[..., 6:9]),
            _mv(_T(rel), s[..., 39:42] + d[..., 9:12]),
            s[..., 42:] + d[..., 41:70],
        ],
        -1,
    ).astype(s.dtype)


def encode_target(state, next_state, next_contact):
    """Last two target fields are binary BCE labels, never predicted logits."""
    d = compute_state_delta(state, next_state)
    c = np.asarray(next_contact)
    if c.shape != d.shape[:-1] + (2,) or not np.isin(c, [0, 1]).all():
        raise ValueError("Expected next left/right binary contacts")
    return np.concatenate([d, c.astype(d.dtype)], -1)


def decode_output(state, output):
    """Decode unnormalized 70-D increments + two contact logits."""
    y = _array(output, OUTPUT_DIM)
    return integrate_state(state, y[..., :70]), expit(y[..., 70:])


class WorldModelIO:
    def __init__(self):
        self.terrain = TerrainQuery()
        self.initial_target = self.terrain.model.keyframe("knees_bent").ctrl.copy()

    def encode_terrain(self, state, terrain_id, *, tile_pose=None):
        """136: 68 signed geometric features, then 68 physical validity bits.

        Optional tile_pose = world (x,y,z,yaw) of the patch spawn frame.
        """
        s = _array(state, 71)
        local = s[..., :36].astype(np.float64)
        if tile_pose is not None:
            pose = np.broadcast_to(_array(tile_pose, 4), s.shape[:-1] + (4,))
            inv = (
                Rotation.from_euler("z", -pose[..., 3].reshape(-1, 1))
                .as_matrix()
                .reshape(s.shape[:-1] + (3, 3))
            )
            local[..., :3] = _mv(inv, s[..., :3] - pose[..., :3])
            local[..., 3:7] = (
                Rotation.from_matrix((inv @ _rot(s)).reshape(-1, 3, 3))
                .as_quat(scalar_first=True)
                .reshape(s.shape[:-1] + (4,))
            )
        gt = self.terrain.query(terrain_id, local, sole_bottom=True)
        h = gt["height"].copy()
        sole = gt["foot_centers_world"][..., 2] - local[..., 2, None]
        h[..., 0] *= -1
        h[..., 36:38] = sole - h[..., 36:38]
        h[..., 38:] -= np.repeat(sole, 15, axis=-1)
        return np.concatenate([np.where(gt["valid"], h, 0.0), gt["valid"]], -1).astype(
            s.dtype
        )

    def build_input(
        self, state, action, prev_action, terrain_id, has_prev, *, tile_pose=None
    ):
        s = encode_state(state)
        a, prev = _array(action, 29), _array(prev_action, 29)
        if a.shape != prev.shape or a.shape[:-1] != s.shape[:-1]:
            raise ValueError("Action shapes must match the state batch")
        prev = np.where(
            np.asarray(has_prev, dtype=bool)[..., None], prev, self.initial_target
        )
        h = self.encode_terrain(state, terrain_id, tile_pose=tile_pose)
        return np.concatenate([s, a, prev, h], -1).astype(s.dtype)

    def encode_batch(self, batch, *, tile_pose=None):
        """ReplayBuffer.get or .sample -> unnormalized input and supervised target."""
        if not np.all(np.isclose(batch["dt"], DT, atol=1e-9, rtol=0)):
            raise ValueError("Expected only full 20 ms transitions")
        x = self.build_input(
            batch["state"],
            batch["action"],
            batch["prev_action"],
            batch["terrain_id"],
            batch["has_prev"],
            tile_pose=tile_pose,
        )
        return x, encode_target(
            batch["state"], batch["next_state"], batch["next_contact"]
        )
