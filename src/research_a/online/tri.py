"""Terrain recombination imagination for the continuous G1 course.

Physical simulation and replay own the original atlas. A separate immutable
atlas packs two local alternatives for each non-flat course. All quantities
except absolute positions keep the original replay coordinate frame.
"""

import copy
import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.online.course_reward import TerrainReward
from research_a.online.gpu_course_depth import WINDOW, GpuImaginedDepth
from research_a.online.sensor_noise import DEPTH_STD_M
from research_a.online.terrain_course import TILE_PITCH, CourseGeometry
from research_a.perception.gpu_depth import GpuDepthSurfaces


def edit(parts, kind, sign):
    """Edit the first crossing. Return the conservative bounds of changed XY."""
    if sign not in (-1, 1):
        raise ValueError("Expected opposite TRI edits")

    def bounds(faces):
        xy = np.concatenate([p.top[:, :2] for p in faces])
        return np.stack((xy.min(0), xy.max(0)))

    if kind == "stairs":
        step = parts[2]
        step.top[:, 2] += sign * min(0.025, float(step.top[0, 2]) * 0.4)
        return bounds([step])
    if kind == "random_boxes":
        candidates = parts[3:-1]
        box = min(
            candidates,
            key=lambda p: (
                max(0, abs(p.top[:, 1].mean() - 4) - np.ptp(p.top[:, 1]) / 2),
                p.top[:, 0].min(),
            ),
        )
        box.top[:, 2] += sign * min(0.03, float(box.top[0, 2]) * 0.45)
        return bounds([box])
    if kind == "gaps":
        left, right = parts[2:4]
        x = left.top[:, 0].max()
        delta = min(0.04, (right.top[:, 0].min() - x) * 0.4)
        left.top[left.top[:, 0] == x, 0] += sign * delta
        return np.array([[x - delta, 0], [x + delta, 8]])
    if kind == "stepping_stones":
        row = parts[2:17]
        for p in row:
            p.top[:, 2] += sign * 0.025
        return bounds(row)
    if kind == "slopes_ridges":
        ramp = parts[2:4]
        for p in ramp:
            p.top[:, 2] *= 1 + sign * 0.15
        return bounds(ramp)
    if kind == "random_rough":
        # Change shared vertices together, preserving the continuous mesh.
        x = np.unique(np.concatenate([p.top[:, 0] for p in parts[2:-1]]))[1]
        changed = []
        for p in parts[2:-1]:
            mask = p.top[:, 0] == x
            if mask.any():
                p.top[mask, 2] += sign * 0.02
                changed.append(p)
        return bounds(changed)
    raise ValueError(f"Unknown TRI terrain {kind}")


def alternatives(atlas):
    if not atlas.pit_floor:
        raise ValueError("TRI requires the continuous pit floor")
    out = copy.copy(atlas)
    out.tiles = []
    specs = []
    ids = np.full((len(atlas.tiles), 2), -1, dtype=np.int64)
    bounds = np.zeros((len(atlas.tiles), 2, 2))
    for i, ((name, cfg), tile) in enumerate(zip(atlas.specs, atlas.tiles, strict=True)):
        if not cfg.profile.startswith("continuous/"):
            raise ValueError("TRI requires continuous course tiles")
        if cfg.profile.split("/")[1] == "0":
            continue
        for j, sign in enumerate((-1, 1)):
            parts, spawn = copy.deepcopy(tile)
            bounds[i] = edit(parts, cfg.kind, sign)
            ids[i, j] = len(out.tiles)
            out.tiles.append((parts, spawn))
            specs.append((f"{name}_tri{sign:+}", cfg))
    if not out.tiles:
        raise ValueError("No editable TRI tiles")
    out.specs = tuple(specs)
    out.columns = math.ceil(math.sqrt(len(out.tiles)))
    out.origins = (
        np.array(
            [(*divmod(t, out.columns), 0) for t in range(len(out.tiles))],
            dtype=np.float32,
        )
        * TILE_PITCH
    )
    return out, ids, bounds


def eligible(bounds, root, feet, history, valid, cmd):
    """Only upcoming edits with clearance for the current stance and pose prefix."""
    lo, hi = bounds.unbind(1)
    front = lo[:, 0]
    distance = front - root[:, 0]
    previous = history[:, :, 0].masked_fill(~valid, -torch.inf).amax(1)
    return (
        (distance >= 0.25)
        & (distance <= 0.95)
        & (cmd[:, 0] > 0.05)
        & (root[:, 1] >= lo[:, 1] - 0.25)
        & (root[:, 1] <= hi[:, 1] + 0.25)
        & (feet[:, :, 0].amax(1) + 0.18 < front)
        & (previous + 0.18 < front)
    )


@dataclass
class Pair:
    batch: dict
    depth: GpuImaginedDepth
    indices: torch.Tensor


class Recombination:
    def __init__(self, env, geo, sensor, config, limit):
        self.limit = limit
        self.source = sensor
        self.original = geo
        atlas, ids, bounds = alternatives(env.atlas)
        self.digest = atlas.replay_geometry()["scene_sha256"]
        device = env.device
        self.ids = torch.as_tensor(ids, device=device)
        self.bounds = torch.as_tensor(bounds, dtype=torch.float32, device=device)
        self.origins = torch.as_tensor(env.atlas.origins, device=device)
        self.targets = torch.as_tensor(atlas.origins, device=device)
        self.geo = g = CourseGeometry(env.model, device, atlas.lookup(device))
        g.tri_paired = True
        g.configure_world(config, atlas)
        g.reward = r = TerrainReward(g, env.joints, tgi=True)
        for key in ("margin_weight", "touchdown_delay", "recovery_weight"):
            setattr(r, key, getattr(geo.reward, key))
        if geo.reward.rims is not None:
            r.enable_hiking(
                env.model,
                atlas,
                radius=config["edge_radius"],
                weight=config["edge_weight"],
            )
        # Share online FPM, activation flag and camera calibration, never depth slots.
        self.sensor = s = copy.copy(sensor)
        s.command = g.command
        s.coverage = torch.zeros_like(sensor.coverage)
        s.branch_shape = (2 * limit, sensor.branch_shape[1])
        s.surfaces = GpuDepthSurfaces(atlas, 2 * limit * s.branch_shape[1], device)
        if s.noise_seed is not None:
            s.surfaces.set_noise(*s.calibration, DEPTH_STD_M)

    @torch.no_grad()
    def prepare(self, replay, batch, branch):
        """Must run before async collection can overwrite the camera archive."""
        source = self.source
        if (
            branch.sensor is not source
            or branch.generation != source.generation
            or branch.offset
        ):
            raise RuntimeError("TRI requires a fresh physical camera prefix")
        rows = batch["env"]
        tile = replay.data["tile"][batch["start"] % replay.capacity, rows].long()
        origin = self.origins[tile]
        state = batch["state"][:, 0]
        feet = self.original.feet(unpack(state))[0] - origin[:, None]
        valid = branch.refs >= 0
        cols = branch.stamps % source.archive_size
        positions = source.position_at[rows[:, None], cols]
        ok = eligible(
            self.bounds[tile],
            state[:, :3] - origin,
            feet,
            positions - origin[:, None],
            valid,
            batch["imagination_command"],
        )
        pick = (
            (ok & (self.ids[tile, 0] >= 0) & valid.any(1))
            .nonzero()
            .flatten()[: self.limit]
        )
        if not len(pick):
            return None
        ix = pick.repeat(2)
        dest = self.ids[tile[pick]].T.flatten()
        shift = self.targets[dest] - origin[ix]
        data = {
            k: v[ix]
            for k, v in batch.items()
            if torch.is_tensor(v) and v.ndim and len(v) == len(rows)
        }
        data["state"][:, :, 0:3] += shift[:, None]
        s = self.sensor
        s.generation += 1
        slots = torch.arange(
            len(ix) * s.branch_shape[1], device=rows.device, dtype=torch.int32
        ).reshape(len(ix), -1)
        refs = slots[:, :WINDOW].contiguous().masked_fill(~valid[ix], -1)
        stamps = branch.stamps[ix]
        a, b = valid[ix].nonzero(as_tuple=True)
        original = ix[a]
        s.surfaces.write(
            refs[a, b],
            positions[original, b] + shift[a],
            source.rotation_at[rows[original], cols[original, b]],
            keys=s.camera_keys(rows[original], stamps[a, b]),
        )
        depth = GpuImaginedDepth(
            s,
            refs,
            stamps,
            branch.start[ix],
            branch.steps[ix],
            None,
            slots[:, WINDOW:],
            rows[ix],
        )
        return Pair(data, depth, pick)


def mix_gradients(actor, original, edited, weight, pairs, *, gradients=None):
    """Preserve captured gradient addresses and leave original critic targets alone."""
    if not 0 < weight < math.inf or pairs < 1 or not torch.isfinite(edited):
        raise ValueError("Invalid TRI update")
    params = [p for p in actor.parameters() if p.requires_grad]
    if gradients is None:
        gradients = torch.autograd.grad(edited, params, allow_unused=True)
    norms = []
    changes = []
    for p, grad in zip(params, gradients, strict=True):
        if grad is None and p.grad is None:
            continue
        if p.grad is None:
            raise RuntimeError("Edited branch introduced an uncaptured actor parameter")
        if grad is None:
            grad = torch.zeros_like(p)
        norms.append(grad.square().sum())
        changes.append((grad - p.grad).square().sum())
        p.grad.lerp_(grad, weight / (1 + weight))
    total = (original.detach() + weight * edited.detach()) / (1 + weight)
    return total, {
        "tri_pairs": pairs,
        "tri_original_loss": original.item(),
        "tri_edited_loss": edited.item(),
        "tri_edited_grad": torch.stack(norms).sum().sqrt().item(),
        "tri_gradient_change": (
            torch.stack(changes).sum().sqrt() * (weight / (1 + weight))
        ).item(),
    }


@contextmanager
def actor_stream(stream):
    """Reuse the captured actor's AccumulateGrad stream, outside graph replay."""
    if stream is None:
        yield
        return
    current = torch.cuda.current_stream(stream.device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            yield
    finally:
        current.wait_stream(stream)


@torch.no_grad()
def paired_metrics(trace):
    """Differences in sensed patches and applied joint targets while both branches live."""
    scan, targets, alive = (torch.stack(x) for x in zip(*trace, strict=True))
    a, b = alive.chunk(2, 1)
    valid = torch.cat((torch.ones_like(a[:1]), torch.minimum(a, b)[:-1])).cumprod(0)
    ha, hb = scan.reshape(*scan.shape[:2], 2, -1)[..., 2:].chunk(2, 1)
    ua, ub = targets.chunk(2, 1)
    seen = (ha - hb).abs().flatten(2).amax(2) > 0.001
    rms = (ua - ub).square().mean(2)
    return {
        "tri_patch_pairs": int((seen & (valid > 0.5)).any(0).sum()),
        "tri_target_rms_rad": float(((rms * valid).sum() / valid.sum()).sqrt()),
    }
