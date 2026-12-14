"""Differentiable G1 state integration, leg FK and library_v1 terrain queries."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize

from research_a.perception.observations import PELVIS_GRID, SOLE_GRID
from research_a.terrains.library import config_from_id, generate_patch


def mv(r, v):
    return (r @ v.unsqueeze(-1)).squeeze(-1)


def skew(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).unflatten(-1, (3, 3))


def expmap(v):
    t = torch.linalg.vector_norm(v, dim=-1, keepdim=True).unsqueeze(-1)
    k = skew(v)
    return (
        torch.eye(3, device=v.device, dtype=v.dtype)
        + torch.sinc(t / torch.pi) * k
        + 0.5 * torch.sinc(t / (2 * torch.pi)).square() * (k @ k)
    )


def heading(r):
    a = normalize(r[..., :2, 0], dim=-1)
    x, y = a.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([x, -y, o, y, x, o, o, o, torch.ones_like(x)], -1).unflatten(
        -1, (3, 3)
    )


def unpack(state):
    w = state[:, 3:4, None]
    k = skew(state[:, 4:7])
    r = torch.eye(3, device=k.device, dtype=k.dtype) + 2 * (w * k + k @ k)
    return (
        state[:, :3],
        r,
        state[:, 7:36],
        state[:, 36:39],
        state[:, 39:42],
        state[:, 42:],
    )


def advance(s, d):
    p, r, q, v, w, dq = s
    rel = expmap(d[:, 3:6])
    return (
        p + mv(heading(r), d[:, :3]),
        r @ rel,
        q + d[:, 12:41],
        v + mv(r, d[:, 6:9]),
        mv(rel.mT, w + d[:, 9:12]),
        dq + d[:, 41:],
    )


class LegKinematics:
    """Two six-joint leg chains in qpos order, with per-foot sole offsets."""

    def feet(self, s):
        p, r, q = s[:3]
        rot = self.rest @ expmap(q[:, :12].reshape(-1, 2, 6, 1) * self.axis)
        foot = p[:, None, :]
        orient = r[:, None]
        for j in range(6):
            foot = foot + mv(orient, self.pos[:, j])
            orient = orient @ rot[:, :, j]
        return foot + mv(orient, self.bottom), orient


class Geometry(LegKinematics):
    """Metric geometry. Spatial bins only shortlist candidates, never average heights."""

    def __init__(self, query, names, device, dtype=torch.float32):
        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=dtype)

        m = query.model
        bodies = np.array([np.arange(2, 8), np.arange(8, 14)])
        joints = m.body_jntadr[bodies]
        assert np.array_equal(m.geom_bodyid[query.feet], bodies[:, -1])
        assert np.array_equal(m.jnt_qposadr[joints].ravel(), np.arange(7, 19))
        assert not m.jnt_pos[joints].any() and not m.qpos0[7:19].any()
        self.pos = tensor(m.body_pos[bodies])
        self.rest = tensor(
            Rotation.from_quat(m.body_quat[bodies].reshape(-1, 4), scalar_first=True)
            .as_matrix()
            .reshape(2, 6, 3, 3)
        )
        self.axis = tensor(m.jnt_axis[joints])
        self.bottom = tensor(
            m.geom_pos[query.feet] - m.geom_size[query.feet] * [0, 0, 1]
        )
        self.pg = tensor(PELVIS_GRID.reshape(-1, 2))
        self.sg = tensor(SOLE_GRID.reshape(-1, 2))
        self.names = names
        # All library polygons are axis-aligned rectangles or half rectangles.
        bins = np.zeros((len(names), 40, 40, 12), np.int32)
        counts = np.zeros(bins.shape[:3], int)
        planes = [[0] * 10]
        for i, name in enumerate(names):
            patches, spawn = generate_patch(config_from_id(str(name)))
            for patch in patches:
                t = patch.top - spawn
                a, b, c = t[:3]
                n = np.cross(b - a, c - a)
                slope = -n[:2] / n[2]
                lo, hi = t[:, :2].min(0), t[:, :2].max(0)
                # Additional half-plane for the diagonal of rough triangles.
                diag = np.zeros(3)
                if len(t) == 3:
                    for u, v in zip(t, np.roll(t, -1, axis=0)):
                        dx, dy = (v - u)[:2]
                        if dx and dy:
                            diag = np.array([-dy, dx, dy * u[0] - dx * u[1]])
                l, h = np.clip(
                    np.floor((np.stack([lo, hi]) + spawn[:2]) * 5).astype(int), 0, 39
                )
                x, y = np.mgrid[l[0] : h[0] + 1, l[1] : h[1] + 1]
                bins[i, x, y, counts[i, x, y]] = len(planes)
                counts[i, x, y] += 1
                planes.append([*lo, *hi, *diag, *slope, a[2] - a[:2] @ slope])
        self.bins = torch.as_tensor(
            bins[..., : counts.max()].copy(), device=device, dtype=torch.long
        )
        self.planes = tensor(planes)
        self.spawn = tensor(spawn[:2])

    def height(self, ids, xy):
        with torch.no_grad():
            ij = ((xy + self.spawn) * 5).long().clamp(0, 39)
            candidates = self.bins[ids[:, None], ij[:, :, 0], ij[:, :, 1]]
            a, b, c, d, e, f, g, u, v, w = self.planes[candidates].unbind(-1)
            x, y = xy.unbind(-1)
            x, y = x[..., None], y[..., None]
            ok = (
                (candidates != 0)
                & (x >= a)
                & (x <= c)
                & (y >= b)
                & (y <= d)
                & (x * e + y * f + g >= -1e-7)
            )
            best = (
                (x * u + y * v + w)
                .masked_fill(~ok, -torch.inf)
                .argmax(-1, keepdim=True)
            )
            selected = candidates.gather(-1, best).squeeze(-1)
            valid = ok.any(-1)
            slope = self.planes[selected][..., 7:]
        return (slope[..., :2] * xy).sum(-1) + slope[..., 2], valid

    def features(self, s, ids, commands):
        p, r, q, v, w, dq = s
        basis = heading(r)
        tilt = basis.mT @ r
        foot, orient = self.feet(s)
        pelvis = p[:, None, :2] + self.pg @ basis[:, :2, :2].mT
        soles = foot[:, :, None, :2] + self.sg @ heading(orient)[..., :2, :2].mT
        xy = torch.cat((p[:, None, :2], pelvis, foot[:, :, :2], soles.flatten(1, 2)), 1)
        z, valid = self.height(ids, xy)
        h = torch.cat(
            (
                p[:, 2:3] - z[:, :1],
                z[:, 1:36] - p[:, 2:3],
                foot[:, :, 2] - z[:, 36:38],
                z[:, 38:] - foot[:, :, 2].repeat_interleave(15, dim=1),
            ),
            1,
        )
        return torch.cat(
            (
                tilt[:, :, 0],
                tilt[:, :, 1],
                mv(r.mT, v),
                w,
                q,
                dq,
                commands,
                torch.where(valid, h, 0.0),
                valid,
            ),
            1,
        )
