"""Shared collision and height geometry for the six G1 terrain families."""

from dataclasses import replace
import hashlib
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from research_a.models.rollout import heading, mv, unpack
from research_a.online.env import FlatG1
from research_a.online.course_grid import BINS, BIN_SIZE, TILE_PITCH
from research_a.online.curriculum import CourseCurriculum, DirectedCurriculum
from research_a.online.low_step import StepGeometry
from research_a.online.staircase import steering
from research_a.simulation.sensors import CAMERA_HZ, MOUNT, camera_rays
from research_a.terrains.geometry import BOTTOM, KINDS, append_patches, slab
from research_a.terrains.library import (
    TRAIN_COLUMNS,
    generate_patch,
    new_scene,
    patch_config,
)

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


def stage_specs(stage, split, rows, variants=1, *, box_layout="v1", m5=False, m6=False):
    kinds = {"B": ("random_rough", "stairs", "slopes_ridges"), "C": ("stairs", "gaps")}
    for name, cfg in course_specs(split, rows, variants):
        if m6:
            yield name+"_m6", replace(cfg,profile="m6")
        elif stage in kinds:
            if cfg.kind in kinds[stage]:
                yield stage + "_" + name, replace(cfg, profile="transfer_" + stage)
        elif stage in (None, "D") and cfg.kind == "random_boxes" and box_layout == "v2":
            profile = "m5_chicane" if m5 else "random_boxes_v2"
            yield name + ("_m5" if m5 else "_boxes_v2"), replace(cfg, profile=profile)
        else:
            yield name, cfg


def stage_patch(cfg):
    if cfg.profile == "m6":
        from research_a.online.m6_course import terrain
        return terrain(cfg, cfg.difficulty)
    if cfg.profile.startswith("continuous/"):
        from research_a.online.continuous_course import scaled_patch
        return scaled_patch(cfg)
    if cfg.profile == "transfer_C":
        start = np.random.default_rng(cfg.seed).uniform(1.9, 2.5)
        gap = cfg.kind == "gaps"
        width = .04 + .20*cfg.difficulty if gap else 1.
        parts = [slab(0, start, 0, 8), slab(start+width, 8, 0, 8)]
        if not gap:
            parts.append(slab(start, start+width, 0, 8, .025+.125*cfg.difficulty))
        return parts, np.array([.30, 4., 0.])
    parts, spawn = generate_patch(cfg)
    if cfg.profile == "transfer_B":
        for part in parts:
            part.top = part.top.astype(float)
            part.top[:, 2] *= .30
    return parts, spawn


class TerrainCourse:
    """A single MuJoCo atlas with a spatial index into the exact same top faces."""

    def __init__(self, specs, *, pit_floor=True):
        self.specs = tuple(specs)
        if not self.specs:
            raise ValueError("Course atlas is empty")
        self.columns = math.ceil(math.sqrt(len(self.specs)))
        self.tiles = [stage_patch(cfg) for _, cfg in self.specs]
        self.pit_floor = pit_floor
        if pit_floor:
            # Use the same finite solid in MJCF, Warp rays and height queries.
            # No floor between tiles. Ordinary patches end at the slab top.
            for parts, _ in self.tiles:
                floor = slab(0., 8., 0., 8., BOTTOM)
                floor.bottom = BOTTOM - 0.05
                parts.append(floor)
        self.origins = np.array(
            [
                (i // self.columns * TILE_PITCH, i % self.columns * TILE_PITCH, 0)
                for i in range(len(self.tiles))
            ],
            dtype=np.float32,
        )

    def replay_geometry(self):
        """One immutable scene and deterministic camera per synchronous replay."""
        digest = hashlib.sha256(self.origins.tobytes())
        for (name, _), (parts, _) in zip(self.specs, self.tiles, strict=True):
            digest.update(name.encode())
            for part in parts:
                digest.update(part.top.tobytes())
                digest.update(np.asarray([part.bottom, part.box], dtype="<f8").tobytes())
        return dict(
            static=True, pit_floor_m=BOTTOM if self.pit_floor else None,
            scene_sha256=digest.hexdigest(), tiles=[name for name, _ in self.specs],
            mount_m=MOUNT.tolist(), camera_hz=CAMERA_HZ, depth_noise=None,
            rays_sha256=hashlib.sha256(camera_rays().tobytes()).hexdigest(),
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

    def walkable(self, xy):
        """The pit floor collides and is visible, but cannot be a spawn or safe foothold."""
        height, valid = self.query(xy)
        return height, valid & (height > BOTTOM + 1e-5)

    @staticmethod
    def lateral(y):
        return y - (y / TILE_PITCH).floor() * TILE_PITCH - 4.0


class CourseGeometry(StepGeometry):
    def __init__(self, model, device, terrain):
        super().__init__(model, device, terrain)
        self.nominal = self.pos.new_tensor([0.45, 0.0, 0.0])
        self.wm_encoding = self.wm_contact = "legacy"

    def configure_world(self, config, atlas):
        from research_a.online.wm_terrain import G1Terrain, versions

        self.wm_encoding, self.wm_contact = versions(config)
        self.contact_offset = self.site_offset if self.wm_contact == "g1" else self.bottom
        if "g1" in (self.wm_encoding, self.wm_contact):
            self.wm_map = G1Terrain.from_course(atlas, self.pos.device)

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
        if self.wm_contact == "g1":
            return self.wm_map.gap(foot, orient)
        points = self.sole_points(foot, orient)
        height, valid = self.terrain.query(points[..., :2])
        return (points[..., 2] - height).masked_fill(~valid, 1).amin(-1)

    def features(self, state, target, previous):
        p, r, q, v, w, dq = state
        tilt = heading(r).mT @ r
        feet, orient = self.feet(state)
        if self.wm_encoding == "g1":
            site = feet + mv(orient, self.site_offset - self.bottom)
            terrain = self.wm_map.features(p, r, site, orient)
            return torch.cat((tilt[:, :, 0], tilt[:, :, 1], mv(r.mT, v), w, q, dq,
                              target, previous, terrain), 1)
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
        height, valid = self.terrain.walkable(points[..., :2])
        return (valid & ((points[..., 2] - height).abs() <= 0.035)).float().mean(-1)


class TerrainG1(FlatG1):
    def __init__(self, n, config, atlas, *, max_steps, training=False, seed=108):
        if n < len(atlas.tiles) and not (training and config.get("tgi_recipe")):
            raise ValueError("At least one environment is required per atlas tile")
        self.tile = None
        self.recovery_starts = None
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
            if config.get("edge_reward", "legacy") == "hiking":
                self.feedback_reward.enable_hiking(
                    self.model, atlas, radius=config.get("edge_radius", .05),
                    weight=config.get("edge_weight", 4.),
                )
        self.directed = bool(config.get("transfer_stage"))
        sampler = DirectedCurriculum if self.directed else CourseCurriculum
        self.curriculum = sampler(atlas, self.device) if training and config.get("tgi_recipe") else None
        if self.curriculum is not None:
            self.tile_origins = self.qpos.new_tensor(atlas.origins)
            self.assignment = torch.full_like(self.tile, -1)
            self.spawn_xy = torch.zeros_like(self.origins[:, :2])
            self.travel_heading = self.qpos.new_zeros(n)
            self.command_distance = self.qpos.new_zeros(n)
        self.continuous = training and config.get("continuous_course", False)
        self.unified_c = self.continuous and config.get("unified_c", False)
        self.cold = None
        if self.continuous and config.get("tgi_cold"):
            from research_a.online.tgi_cold import ColdStarts
            self.cold = ColdStarts(n, self.device)
        self.route = None
        if config.get("btp_routes"):
            from research_a.online.btp_routes import WIDTH, M5_WIDTH
            self.route = self.qpos.new_zeros(n, M5_WIDTH if config.get("m5") else WIDTH)
        self.vary_commands = config.get("vary_commands", True)
        if self.continuous:
            if self.unified_c:
                from research_a.online.unified_course import UnifiedCurriculum
                self.curriculum = UnifiedCurriculum(atlas, self.device)
                self.velocity_goal = self.qpos.new_zeros(n, 2)
            else:
                from research_a.online.continuous_course import ContinuousCurriculum, local_starts, capsule_probes
                from research_a.online.m6_curriculum import M6Curriculum
                course = M6Curriculum if config.get("hard_course") else ContinuousCurriculum
                self.curriculum = course(
                    atlas, self.device, flat_only=config.get("flat_only", False)
                )
                probes = None
                if config.get("checked_starts"):
                    probes = self.qpos.new_tensor(capsule_probes(self.model, self.initial.cpu().numpy()))
                self.local_starts = local_starts(self.surface, self.tile_origins, probes)
            self.draw = [torch.zeros_like(self.tile, dtype=torch.bool if i == 3 else torch.long)
                         for i in range(5)]
            self.speed_error = torch.zeros_like(self.command_distance)
        self.m6 = training and config.get("m6",False)
        if self.m6:
            self.omni = torch.zeros_like(self.tile,dtype=torch.bool)
        self.training = training
        self.reset()

    def training_command(self, geo, state):
        cmd = geo.command(state)
        cmd[:, 0] = self.velocity_goal[:, 0]
        cmd[:, 1] += self.velocity_goal[:, 1]
        return cmd.masked_fill(self.velocity_goal[:, :1] == 0, 0)

    @torch.no_grad()
    def reset(self, ids=None):
        super().reset(ids)
        if self.tile is None:
            return
        rows = slice(None) if ids is None else ids
        if self.curriculum is not None:
            count = len(self.tile[rows])
            if self.continuous:
                assignment, *draw = self.curriculum.sample(count, self.rng)
                if self.m6:
                    free = torch.rand(count, device=self.device, generator=self.rng) < .50
                    self.omni[rows] = free
                    assignment = torch.where(free,self.curriculum.tiles[draw[0],0,0],assignment)
                    draw[1] = draw[1].masked_fill(free,0)
                    draw[3] = draw[3] & ~free
                for dst, value in zip(self.draw, draw, strict=True):
                    dst[rows] = value
            else:
                assignment = torch.multinomial(self.curriculum.probabilities(), count, replacement=True, generator=self.rng)
            self.assignment[rows] = assignment
            if self.directed:
                self.tile[rows] = assignment
                origin = self.tile_origins[assignment]
                self.origins[rows] = origin
                jitter = torch.rand(count, 2, device=self.device, generator=self.rng) - .5
                self.qpos[rows, :2] = origin[:, :2] + jitter.new_tensor([.30, 4.])
                self.qpos[rows, 1] += .16*jitter[:, 1]
                if self.continuous:
                    if not self.unified_c:
                        choice = torch.randint(self.local_starts.shape[1], (count,), device=self.device, generator=self.rng)
                        start = self.local_starts[assignment, choice]
                        local = self.draw[3][rows]
                        pose = origin + start
                        pose[:, 2] += self.initial[2]
                        self.qpos[rows, :3] = torch.where(local[:, None], pose, self.qpos[rows, :3])
                    if self.m6:
                        self.qpos[rows,:2] = torch.where(free[:,None],origin[:,:2]+4.,self.qpos[rows,:2])
                    self.spawn_xy[rows] = self.qpos[rows, :2]
                    self.speed_error[rows] = 0
                    if self.unified_c:
                        from research_a.online.unified_course import command_offsets
                        draws = torch.rand(count, 3, device=self.device, generator=self.rng)
                        self.velocity_goal[rows] = command_offsets(
                            draws, (self.draw[1][rows] == 0) & self.vary_commands
                        )
                self.qvel[rows, :2] = .02*jitter
                if self.cold is not None:
                    self.cold.reset(rows, self.draw[1][rows] == 0, self.qvel, self.rng)
                if self.m6:
                    self.qvel[rows] = self.qvel[rows].masked_fill(free[:,None],0.)
                    self.cold.explore[rows] &= ~free
                if self.route is not None:
                    from research_a.online import btp_routes
                    enabled = (self.draw[1][rows] > 0) | self.cold.explore[rows]
                    # Local starts have been collision-checked at zero yaw.
                    btp_routes.reset(self, rows, self.curriculum.current[self.draw[0][rows]], enabled)
                    self.qpos[rows, 3] = torch.where(local, 1., self.qpos[rows, 3])
                    self.qpos[rows, 6] = torch.where(local, 0., self.qpos[rows, 6])
                if self.recovery_starts is not None:
                    self.recovery_starts.reset(self, ids)
                return
            self.tile[rows] = assignment // 16
            self.origins[rows] = self.tile_origins[self.tile[rows]]
            random = torch.rand(count, 3, device=self.device, generator=self.rng)
            quadrant = assignment % 16 // 4
            shift = torch.stack((quadrant // 2, quadrant % 2), 1) * .5 + random[:, :2]*.5 - .5
            xy = self.origins[rows, :2] + 4. + shift
            height, valid = self.surface.walkable(xy)
            # Spawn over a nearby solid patch when the chosen cell contains a hole.
            for offset in (.15, -.15, .30, -.30, .45, -.45):
                other = xy.clone()
                other[:, 0] += offset
                z, ok = self.surface.walkable(other)
                take = ~valid & ok
                xy = torch.where(take[:, None], other, xy)
                height = torch.where(take, z, height)
                valid |= ok
            if not valid.all():
                # Even wide pits must never become spawn surfaces. The entry
                # strip is solid in all six families.
                entry = self.origins[rows, :2] + xy.new_tensor([0.30, 4.0])
                z, ok = self.surface.walkable(entry)
                if not (ok | valid).all():
                    raise RuntimeError("No safe course spawn")
                xy = torch.where(valid[:, None], xy, entry)
                height = torch.where(valid, height, z)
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
        if self.route is not None:
            from research_a.online import btp_routes
            stage = torch.full_like(self.steps[rows], 8)
            btp_routes.reset(self, rows, stage, torch.ones_like(stage, dtype=torch.bool))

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
        if self.m6:
            timeout |= self.omni & (self.steps >= 400)
            self.passed &= ~self.omni
        if self.curriculum is not None and self.directed:
            ended = timeout | fallen | self.exited | self.passed
            if self.continuous:
                group, level, role, partial, epoch = self.draw
                scored = ended & ~self.omni if self.m6 else ended
                self.curriculum.record(*(x[scored] for x in self.draw), self.passed[scored])
                self.speed_error += (next_state[:, 36]-.45).abs()
                # Count early failures once. Missing time contributes zero speed.
                done = ((self.steps == 250) | (ended & (self.steps < 250))) & (level == 0) & ~partial
                if self.cold is not None:
                    done &= ~self.cold.explore
                if self.m6:
                    done &= ~self.omni
                alive = (self.steps == 250) & ~fallen & ~self.exited
                distance = next_state[:, 0] - self.spawn_xy[:, 0]
                error = (self.speed_error + (250-self.steps).clamp_min(0)*.45)/250
                if not self.unified_c:
                    self.curriculum.gait(torch.stack((alive.float(), distance, error), 1)[done])
            else:
                self.curriculum.record(self.assignment[ended], self.passed[ended])
        elif self.curriculum is not None:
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
