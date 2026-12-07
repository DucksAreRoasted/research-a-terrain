"""Measure a short terrain memory under known G1 poses, before adding odometry."""

import argparse
from pathlib import Path

import numpy as np

from g1_scene import (CAMERA_HZ, DEFAULT_MODEL, EDGE, STEP_HEIGHT, MOUNT, MujocoCamera, NewtonCamera,
                      camera_rays, scene_xml, yaw_rotation)

CELL = 0.025
MAX_AGE = 2.0
DT = 1 / CAMERA_HZ


def window(x, y):
    return np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)


FRONT = window(np.linspace(.45, 1.65, 7), np.linspace(-.32, .32, 5))
FEET = window(np.linspace(-.20, .20, 5), [-.12, 0., .12])


class TerrainMemory:
    def __init__(self, *, max_age_steps=None, cell_size=CELL):
        self.cell_size = cell_size
        self.max_age_steps = max_age_steps
        self.cells = {}

    def cutoff(self, t, control_step):
        if self.max_age_steps is None:
            return t - MAX_AGE, t
        if control_step is None:
            raise ValueError("A control step is required for a step-based map")
        return control_step - self.max_age_steps, control_step

    def update(self, points, t, control_step=None):
        cutoff, stamp = self.cutoff(t, control_step)
        self.cells = {key: entry for key, entry in self.cells.items() if entry[2] >= cutoff}
        bins = np.floor(points[:, :2] / self.cell_size).astype(int)
        keys, index = np.unique(bins, axis=0, return_inverse=True)
        # Highest surface per fine cell per frame. A vertical riser may share a cell.
        heights = np.full(len(keys), -np.inf)
        np.maximum.at(heights, index, points[:, 2])
        for key, h in zip(keys, heights):
            self.cells[tuple(key)] = (h, t, stamp)

    def sample(self, xy, t, control_step=None):
        cutoff, _ = self.cutoff(t, control_step)
        bins = np.floor(xy.reshape(-1, 2) / self.cell_size).astype(int)
        samples = []
        for key in bins:
            entry = self.cells.get(tuple(key))
            samples.append(entry[:2] if entry and entry[2] >= cutoff else (np.nan, np.nan))
        values = np.array(samples).reshape(*xy.shape[:-1], 2)
        return values[..., 0], t - values[..., 1]


def replay(cam, rays, angle):
    memory = TerrainMemory()
    yaw = np.deg2rad(angle)
    rot = yaw_rotation(yaw)
    records = {name: [] for name in ("front_height", "front_age", "foot_height", "foot_age",
                                     "foot_truth", "pelvis_xyz", "t")}
    for frame, x in enumerate(np.linspace(-.35, 1.06, 3 * CAMERA_HZ + 1)):
        t = frame * DT
        xyz = np.array([x, (x-EDGE)*np.tan(yaw), .793])
        ranges = cam.capture(xyz, yaw)
        valid = (ranges > .05) & (ranges < 4.)
        local = MOUNT + rays[valid] * ranges[valid, None]
        # Only the defined forward footprint writes to memory.
        keep = ((local[:, 0] >= .35) & (local[:, 0] <= 1.75) & (abs(local[:, 1]) <= .40))
        points = xyz + local[keep] @ rot.T
        memory.update(points, t)
        for prefix, grid in (("front", FRONT), ("foot", FEET)):
            xy = xyz[:2] + grid @ rot[:2, :2].T
            height, age = memory.sample(xy, t)
            records[prefix+"_height"].append(height)
            records[prefix+"_age"].append(age)
        foot_xy = xyz[:2] + FEET @ rot[:2, :2].T
        truth = ((foot_xy[..., 0] >= EDGE) & (foot_xy[..., 0] <= EDGE+2)
                 & (abs(foot_xy[..., 1]) <= 1)) * STEP_HEIGHT
        records["foot_truth"].append(truth)
        records["pelvis_xyz"].append(xyz)
        records["t"].append(t)
    records = {k: np.asarray(v) for k, v in records.items()}
    # Estimate edge at y=0 from adjacent cells bracketing the half-height crossing.
    scan = np.arange(.65+CELL/2, 1.4, CELL)
    h, _ = memory.sample(np.column_stack((scan, np.zeros_like(scan))), t)
    crossing = np.flatnonzero((h[:-1] < STEP_HEIGHT/2) & (h[1:] >= STEP_HEIGHT/2))
    edge = np.mean(scan[crossing[0]:crossing[0]+2]) if len(crossing) == 1 else np.nan
    records["estimated_edge_x"] = edge
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", choices=["mujoco", "newton"])
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda:0", help="Newton Warp device")
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    xml, rays = scene_xml(args.model), camera_rays()
    cam = MujocoCamera(xml, rays) if args.engine == "mujoco" else NewtonCamera(xml, rays, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for angle in [0, 20]:
        data = replay(cam, rays, angle)
        np.savez_compressed(args.output/f"{args.engine}_{angle}deg.npz", **data)
        near_edge = abs(data["pelvis_xyz"][:, 0] - EDGE) < .20
        height = data["foot_height"][near_edge]
        error = abs(height-data["foot_truth"][near_edge])
        valid = np.isfinite(height)
        edge_error = abs(data["estimated_edge_x"]-EDGE)
        wrong_level = ((height >= STEP_HEIGHT/2) != (data["foot_truth"][near_edge] > 0)) & valid
        print(f"{args.engine} {angle} deg | near-edge coverage {valid.sum()}/{valid.size} | "
              f"wrong level {wrong_level.sum()} | MAE {100*np.nanmean(error):.3f} cm | "
              f"max {100*np.nanmax(error):.2f} cm | edge error {100*edge_error:.2f} cm | "
              f"final frame youngest cell {np.nanmin(data['foot_age'][-1]):.2f} s")


if __name__ == "__main__":
    main()
