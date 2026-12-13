"""Causal short depth histories for real collection and model rollouts."""

from collections import deque

import mujoco
import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.perception.observations import PELVIS_GRID
from research_a.perception.pstm_batch import DepthBank, prepared_depth
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.robots.g1 import CONTROL_DT
from research_a.simulation.sensors import CAMERA_HZ, MOUNT, MujocoCamera, camera_rays

DEPTH_AGE = 74  # Strictly less than 1.5 seconds at the control rate.
EXPOSURE_STEPS = round(1 / (CONTROL_DT * CAMERA_HZ))


def causal_frames(history, episode, tick):
    return [
        frame
        for generation, frame in history
        if generation == episode and tick - DEPTH_AGE <= frame.tick <= tick
    ]


class CourseDepth:
    def __init__(self, atlas, count, device, replay_capacity=200):
        scene = mujoco.MjSpec()
        atlas.add_to(scene)
        self.rays = camera_rays()
        self.camera = MujocoCamera(scene.compile(), self.rays)
        mujoco.mj_forward(self.camera.model, self.camera.data)
        self.device = str(device)
        self.archive = [deque() for _ in range(count)]
        self.max_age = replay_capacity + DEPTH_AGE
        self.physical_exposures = 0
        self.imagined_exposures = 0
        self.paired_starts = 0
        self.valid = self.total = 0

    @staticmethod
    def poses(state):
        return [v.detach().cpu().numpy() for v in state[:2]]

    @staticmethod
    def basis(rotation):
        forward = rotation[..., :2, 0]
        forward = forward / np.linalg.norm(forward, axis=-1, keepdims=True).clip(1e-8)
        return np.stack(
            (forward, np.stack((-forward[..., 1], forward[..., 0]), -1)), -2
        )

    def expose(self, position, rotation, tick):
        raw = self.camera.capture_at(position, rotation)
        points = organized_points(self.rays, raw, MOUNT)
        mapper = ShortTerrainMap(DEPTH_AGE, device=self.device, register_vertical=False)
        mapper.ingest(
            points, position, rotation, self.basis(rotation), tick * CONTROL_DT, tick
        )
        return prepared_depth(mapper)[0]

    @torch.no_grad()
    def read(self, positions, rotations, histories, ticks):
        windows, records, ids = [], [], {}
        for history in histories:
            indices = []
            for frame in history:
                key = id(frame)
                if key not in ids:
                    ids[key] = len(records)
                    records.append(frame)
                indices.append(ids[key])
            windows.append(indices)
        if not records:
            raise RuntimeError("No causal depth exposures for the entire batch")
        xy = PELVIS_GRID @ self.basis(rotations)[:, None] + positions[:, None, None, :2]
        query = DepthBank(records, self.device).queries(
            windows, np.asarray(ticks, dtype=np.int32), xy
        )
        query.launch()
        z = query.height.numpy()
        valid = np.isfinite(z)
        measured = np.where(valid, z, 0)
        mean = measured.sum(1, keepdims=True) / valid.sum(1, keepdims=True).clip(1)
        self.valid += int(valid.sum())
        self.total += valid.size
        values = np.concatenate(
            (np.where(valid, (measured - mean) * 10, 0), valid - 1), axis=1
        )
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def observe(self, raw, steps, episodes, tick):
        positions, rotations = self.poses(unpack(raw))
        histories = []
        for i, (step, episode) in enumerate(
            zip(steps.tolist(), episodes.tolist(), strict=True)
        ):
            frames = self.archive[i]
            while frames and frames[0][1].tick < tick - self.max_age:
                frames.popleft()
            if step % EXPOSURE_STEPS == 0 and (not frames or frames[-1][1].tick < tick):
                frames.append((episode, self.expose(positions[i], rotations[i], tick)))
                self.physical_exposures += 1
            histories.append(causal_frames(frames, episode, tick))
        return self.read(positions, rotations, histories, [tick] * len(histories))

    def branch(self, replay, batch):
        starts = batch["start"]
        rows = batch["env"]
        slots = starts % replay.capacity
        episodes = replay.data["episode"][slots, rows].tolist()
        steps = replay.data["step"][slots, rows].tolist()
        snapshot = replay.data.get("terrain_observation")
        recorded = None if snapshot is None else snapshot[slots, rows]
        ticks = starts.tolist()
        windows = [
            causal_frames(self.archive[row], episode, tick)
            for row, episode, tick in zip(rows.tolist(), episodes, ticks, strict=True)
        ]
        return ImaginedDepth(self, windows, ticks, steps, recorded)

    def metrics(self):
        return dict(
            depth_exposures_physical=self.physical_exposures,
            depth_exposures_imagined=self.imagined_exposures,
            depth_replayed_start_matches=self.paired_starts,
            depth_valid_fraction=self.valid / max(1, self.total),
        )


class ImaginedDepth:
    def __init__(self, sensor, histories, ticks, steps, recorded):
        self.sensor = sensor
        self.histories = histories
        self.ticks = ticks
        self.steps = steps
        self.recorded = recorded
        self.offset = 0

    @torch.no_grad()
    def __call__(self, state):
        positions, rotations = self.sensor.poses(state)
        ticks = [tick + self.offset for tick in self.ticks]
        for i, (tick, step) in enumerate(zip(ticks, self.steps, strict=True)):
            history = self.histories[i]
            self.histories[i] = [
                frame for frame in history if frame.tick >= tick - DEPTH_AGE
            ]
            if self.offset and (step + self.offset) % EXPOSURE_STEPS == 0:
                self.histories[i].append(
                    self.sensor.expose(positions[i], rotations[i], tick)
                )
                self.sensor.imagined_exposures += 1
        observed = self.sensor.read(positions, rotations, self.histories, ticks)
        if self.offset == 0 and self.recorded is not None:
            torch.testing.assert_close(observed, self.recorded, rtol=0, atol=0)
            self.sensor.paired_starts += len(observed)
        self.offset += 1
        return observed
