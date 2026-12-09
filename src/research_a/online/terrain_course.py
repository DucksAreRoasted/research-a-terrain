"""Shared collision and height geometry for the six G1 terrain families."""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from research_a.models.rollout import heading, mv, unpack
from research_a.online.env import FlatG1
from research_a.online.curriculum import CourseCurriculum
from research_a.online.low_step import StepGeometry
from research_a.online.staircase import steering
from research_a.terrains.geometry import KINDS, append_patches
from research_a.terrains.library import (
    TRAIN_COLUMNS,
    generate_patch,
    new_scene,
    patch_config,
)

TILE_PITCH = 10.0
BIN_SIZE = 0.25
BINS = 32
FINISH = 7.65
HALF_WIDTH = 3.85


def course_specs(split, rows, variants=1):
    for row in rows:
        for col, kind in enumerate(KINDS):
            if split == "train":
                first = TRAIN_COLUMNS.index(kind)
                for variant in range(variants):
                    yield (
                        f"{split}_r{row:02d}_c{first + variant:02d}",
                        patch_config(split, row, first + variant),
                    )
            else:
                yield f"{split}_r{row:02d}_c{col:02d}", patch_config(split, row, col)


class TerrainCourse:
    """A single MuJoCo atlas with a spatial index into the exact same top faces."""

    def __init__(self, specs):
        self.specs = tuple(specs)
        if not self.specs:
            raise ValueError("Course atlas is empty")
        self.columns = math.ceil(math.sqrt(len(self.specs)))
        self.tiles = [generate_patch(cfg) for _, cfg in self.specs]
        self.origins = np.array(
            [
                (i // self.columns * TILE_PITCH, i % self.columns * TILE_PITCH, 0)
                for i in range(len(self.tiles))
            ],
            dtype=np.float32,
        )

    def add_to(self, spec):
        scene = new_scene("online_course")
        for i, ((parts, _), origin) in enumerate(
            zip(self.tiles, self.origins, strict=True)
        ):
            append_patches(scene, parts, -origin, f"course_{i:02d}")
        source = mujoco.MjSpec.from_string(ET.tostring(scene, encoding="unicode"))
        spec.attach(source, prefix="", frame=spec.worldbody.add_frame())

    def lookup(self, device):
        faces = [np.zeros(15)]
        faces[0][0] = -1e6
        buckets = [[] for _ in range(len(self.tiles) * BINS * BINS)]
        for tile, (parts, _) in enumerate(self.tiles):
            for part in parts:
                top = part.top
                edges = np.roll(top, -1, axis=0) - top
                normal = np.cross(edges[0], edges[1])
                slope = -normal[:2] / normal[2]
                plane = np.r_[top[0, 2] - slope @ top[0, :2], slope]
                inward = np.stack((-edges[:, 1], edges[:, 0]), axis=1)
                sides = np.column_stack((-(inward * top[:, :2]).sum(1), inward))
                row = np.zeros(15)
                row[:3] = plane
                row[3 : 3 + sides.size] = sides.flatten()
                faces.append(row)
                low = (
                    np.floor((top[:, :2].min(0) - 1e-6) / BIN_SIZE)
                    .astype(int)
                    .clip(0, BINS - 1)
                )
                high = (
                    np.floor((top[:, :2].max(0) + 1e-6) / BIN_SIZE)
                    .astype(int)
                    .clip(0, BINS - 1)
                )
                for x in range(low[0], high[0] + 1):
                    for y in range(low[1], high[1] + 1):
                        buckets[(tile * BINS + x) * BINS + y].append(len(faces) - 1)
        index = np.zeros((len(buckets), max(map(len, buckets))), dtype=np.int64)
        for i, bucket in enumerate(buckets):
            index[i, : len(bucket)] = bucket
        return CourseSurface(
            torch.as_tensor(np.array(faces), device=device, dtype=torch.float32),
            torch.as_tensor(index, device=device),
            self.columns,
            len(self.tiles),
        )


class CourseSurface:
    def __init__(self, faces, bins, columns, count):
        self.faces, self.bins = faces, bins
        self.columns, self.count = columns, count

    def query(self, xy):
        grid = (xy / TILE_PITCH).floor().long()
        tile = grid[..., 0] * self.columns + grid[..., 1]
        local = xy - grid * TILE_PITCH
        bins = (local / BIN_SIZE).floor().long()
        inside = (
            (grid >= 0).all(-1)
            & (grid[..., 1] < self.columns)
            & (tile < self.count)
            & (bins < BINS).all(-1)
        )
        indices = tile.clamp(0, self.count - 1) * BINS + bins[..., 0].clamp(0, BINS - 1)
        indices = indices * BINS + bins[..., 1].clamp(0, BINS - 1)
        faces = self.faces[self.bins[indices]].unflatten(-1, (5, 3))
        evaluated = faces[..., 0] + (faces[..., 1:] * local[..., None, None, :]).sum(-1)
        valid_face = (evaluated[..., 1:] >= -1e-6).all(-1)
        highest = evaluated[..., 0].masked_fill(~valid_face, -1e6).amax(-1)
        valid = inside & (highest > -1e5)
        return torch.where(valid, highest, 0), valid

    @staticmethod
    def lateral(y):
        return y - (y / TILE_PITCH).floor() * TILE_PITCH - 4.0


class CourseGeometry(StepGeometry):
    def __init__(self, model, device, terrain):
        super().__init__(model, device, terrain)
        self.nominal = self.pos.new_tensor([0.45, 0.0, 0.0])

    def command(self, state):
        p, *rest = state
        lateral = self.terrain.lateral(p[:, 1])
        local = torch.stack((p[:, 0], lateral, p[:, 2]), 1)
        nominal = self.nominal.expand(len(p), 3)
        return steering(
            (local, *rest), nominal, lateral_gain=0.6, yaw_gain=0.35, lateral_limit=0.08
        )

    def observations(self, state):
        p, r = state[:2]
        xy = p[:, None, :2] + self.pelvis_grid @ heading(r)[:, :2, :2].mT
        height, valid = self.terrain.query(xy)
        return height, valid

    def actor_features(self, state):
        height, valid = self.observations(state)
        mean = height.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        return torch.cat(
            (torch.where(valid, (height - mean) * 10, 0), valid.float() - 1), 1
        )

    def sole_gap(self, foot, orient):
        points = self.sole_points(foot, orient)
        height, valid = self.terrain.query(points[..., :2])
        return (points[..., 2] - height).masked_fill(~valid, 1).amin(-1)

    def features(self, state, target, previous):
        p, r, q, v, w, dq = state
        tilt = heading(r).mT @ r
        feet, orient = self.feet(state)
        probes = self.sole_points(feet, orient)
        pxy = p[:, None, :2] + self.pelvis_grid @ heading(r)[:, :2, :2].mT
        xy = torch.cat(
            (p[:, None, :2], pxy, feet[..., :2], probes[..., :2].flatten(1, 2)), 1
        )
        height, valid = self.terrain.query(xy)
        pelvis = p[:, 2:3] - height[:, :1]
        feet_z = feet[..., 2]
        relative = torch.cat(
            (
                pelvis,
                height[:, 1:36] - p[:, 2:3],
                feet_z - height[:, 36:38],
                height[:, 38:] - feet_z.repeat_interleave(15, 1),
            ),
            1,
        )
        # In a void the separate validity bit carries the missing-surface signal.
        # Keep the relative-height channels referenced to z=0 in those cells,
        # since their E6 centers and scales were calibrated on that plane.
        return torch.cat(
            (
                tilt[:, :, 0],
                tilt[:, :, 1],
                mv(r.mT, v),
                w,
                q,
                dq,
                target,
                previous,
                relative,
                valid.float(),
            ),
            1,
        )

    def support_fraction(self, state):
        points = self.points(state)
        height, valid = self.terrain.query(points[..., :2])
        return (valid & ((points[..., 2] - height).abs() <= 0.035)).float().mean(-1)


class TerrainG1(FlatG1):
    def __init__(self, n, config, atlas, *, max_steps, training=False, seed=108):
        if n < len(atlas.tiles) and not (training and config.get("tgi_recipe")):
            raise ValueError("At least one environment is required per atlas tile")
        self.tile = None
        super().__init__(
            n,
            foot_sensors=True,
            config=config,
            terrain=atlas,
            ground_plane=False,
            max_steps=max_steps,
        )
        self.atlas = atlas
        self.surface = atlas.lookup(self.device)
        self.tile = torch.arange(n, device=self.device) % len(atlas.tiles)
        self.origins = self.qpos.new_tensor(atlas.origins)[self.tile]
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.feedback_reward = None
        if config.get("tgi_feedback"):
            from research_a.online.course_reward import TerrainReward
            geometry = CourseGeometry(self.model, self.device, self.surface)
            self.feedback_reward = TerrainReward(geometry, self.joints, tgi=True)
        self.curriculum = CourseCurriculum(atlas, self.device) if training and config.get("tgi_recipe") else None
        if self.curriculum is not None:
            self.tile_origins = self.qpos.new_tensor(atlas.origins)
            self.assignment = torch.full_like(self.tile, -1)
            self.spawn_xy = torch.zeros_like(self.origins[:, :2])
            self.travel_heading = self.qpos.new_zeros(n)
            self.command_distance = self.qpos.new_zeros(n)
        self.training = training
        self.reset()

    @torch.no_grad()
    def reset(self, ids=None):
        super().reset(ids)
        if self.tile is None:
            return
        rows = slice(None) if ids is None else ids
        if self.curriculum is not None:
            count = len(self.tile[rows])
            assignment = torch.multinomial(self.curriculum.probabilities(), count, replacement=True, generator=self.rng)
            self.assignment[rows] = assignment
            self.tile[rows] = assignment // 16
            self.origins[rows] = self.tile_origins[self.tile[rows]]
            random = torch.rand(count, 3, device=self.device, generator=self.rng)
            quadrant = assignment % 16 // 4
            shift = torch.stack((quadrant // 2, quadrant % 2), 1) * .5 + random[:, :2]*.5 - .5
            xy = self.origins[rows, :2] + 4. + shift
            height, valid = self.surface.query(xy)
            # Spawn over a nearby solid patch when the chosen cell contains a hole.
            for offset in (.15, -.15, .30, -.30, .45, -.45):
                other = xy.clone()
                other[:, 0] += offset
                z, ok = self.surface.query(other)
                take = ~valid & ok
                xy = torch.where(take[:, None], other, xy)
                height = torch.where(take, z, height)
                valid |= ok
            yaw = ((assignment % 4 + random[:, 2]) * (math.pi/2)) - math.pi
            self.travel_heading[rows] = yaw
            self.qpos[rows, 3] = (yaw/2).cos()
            self.qpos[rows, 6] = (yaw/2).sin()
            self.qpos[rows, :2] = xy
            self.qpos[rows, 2] += height
            self.spawn_xy[rows] = xy
            self.command_distance[rows] = 0.
            return
        origin = self.origins[rows]
        start = origin + self.qpos.new_tensor([0.30, 4.0, 0.0])
        random = torch.rand((len(start), 3), device=self.device, generator=self.rng)
        if self.training:
            start[:, 0] += 1.1 * (random[:, 0] < 0.55)
            start[:, 1] += 0.16 * (random[:, 1] - 0.5)
            half_yaw = 0.12 * (random[:, 2] - 0.5)
            self.qpos[rows, 3] = half_yaw.cos()
            self.qpos[rows, 6] = half_yaw.sin()
        self.qpos[rows, :3] += start
        self.qvel[rows, :2] = 0.02 * (random[:, :2] - 0.5)

    @torch.no_grad()
    def step(self, actions):
        next_state, target, fallen, timeout = super().step(actions)
        local = next_state[:, :2] - self.origins[:, :2]
        self.exited = (local[:, 0] < 0) | ((local[:, 1] - 4.0).abs() > HALF_WIDTH)
        if self.feedback_reward is None:
            height, valid = self.surface.query(next_state[:, :2])
            fallen |= valid & (next_state[:, 2] - height < 0.43)
        else:
            fallen = self.feedback_reward.termination(unpack(next_state), soft=False)
            timeout = self.steps >= self.max_steps
        self.passed = (local[:, 0] >= FINISH) & ~(fallen | self.exited)
        if self.curriculum is not None:
            self.exited = ((local[:, :2] < 0) | (local[:, :2] >= 8)).any(1)
            self.command_distance += .45 * .02
            distance = (next_state[:, :2] - self.spawn_xy).norm(dim=1)
            commanded = (self.command_distance + (self.max_steps-self.steps).clamp_min(0)*.02*.45) * .8
            walked = distance > commanded.clamp_max(4.)
            ended = timeout | fallen | self.exited
            self.curriculum.record(self.assignment[ended], walked[ended])
            self.passed = walked & ended & ~fallen
        self.fallen = fallen & ~self.exited
        failed = fallen | self.exited
        return next_state, target, failed, (timeout | self.passed) & ~failed
