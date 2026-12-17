"""Interactive G1 locomotion on a continuous six-lane MuJoCo course."""

import argparse
import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from research_a.online.actions import JointTargets
from research_a.online.collector import proprioception
from research_a.online.env import flat_model
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import TerrainCourse, stage_specs
from research_a.robots.g1 import CONTROL_DECIMATION
from research_a.terrains.geometry import slab
from scripts.online.evaluate_btp import load_policy
from scripts.online.hiking_park import backdrop, hiking_tile

ROOT = Path(__file__).resolve().parents[2]
LANES = ("碎石起伏", "连续楼梯", "沟壑", "梅花桩", "交错箱体", "坡地山脊")
COLORS = ("#79babb", "#ecab67", "#77aade", "#a393d1", "#d77c64", "#85b789")
LEVELS = ("基础", "进阶", "挑战")
X = (6.0, 18.0, 30.0)
Y = (52.0, 42.0, 32.0, 22.0, 12.0, 2.0)
WIDTH, HEIGHT = 44.0, 62.0


class Park(TerrainCourse):
    def add_to(self, spec):
        super().add_to(spec)
        if not self.classic:
            backdrop(spec)
        spec.add_texture(
            type=mj.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.09, 0.27, 0.47],
            rgb2=[0.78, 0.88, 0.94],
            width=512,
            height=3072,
        )
        spec.worldbody.add_light(
            type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[22.0, 31.0, 28.0],
            dir=[0.45, -0.45, -1.0],
            diffuse=[0.47, 0.45, 0.43],
            specular=[0.04, 0.04, 0.04],
            castshadow=True,
        )


def make_map(classic=False, m6_map=False):
    rows = [1, 5, 9] if m6_map else [1, 4, 8]
    atlas = Park(
        stage_specs("D", "validation", rows, box_layout="v2", m5=True, m6=m6_map)
    )
    atlas.classic = classic
    if not classic and not m6_map:
        for k, (parts, spawn) in enumerate(atlas.tiles):
            atlas.tiles[k] = (hiking_tile(k % 6, k // 6) + [parts[-1]], spawn)
    locations = [(x, y, 0.0) for x in X for y in Y]
    roads = [slab(a, b, 0, HEIGHT) for a, b in ((0, 6), (14, 18), (26, 30), (38, 44))]
    for x in X:
        for y in range(0, 61, 10):
            roads.append(slab(x, x + 8, y, y + 2))
    atlas.tiles.append((roads, np.zeros(3)))
    atlas.origins = np.asarray(locations + [(0, 0, 0)], dtype=np.float32)
    return atlas


def wish(keys, speed):
    x = int("W" in keys) - int("S" in keys)
    y = int("A" in keys) - int("D" in keys)
    turn = int("Q" in keys) - int("E" in keys)
    norm = max(1.0, math.hypot(x, y))
    return np.array(
        [
            x * (speed if x > 0 else min(speed, 0.30)) / norm,
            y * min(speed, 0.30) / norm,
            turn * 0.68,
        ]
    )


def yaw_of(q):
    w, x, y, z = q[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def closest(x, y):
    return min(range(6), key=lambda j: abs(y - Y[j] - 4)), min(
        range(3), key=lambda j: abs(x - X[j] - 4)
    )


def latest():
    folder = ROOT / "results/btp/memory/run"
    files = [p for p in folder.glob("weights_*.pt") if p.stem[8:].isdigit()]
    if not files:
        raise FileNotFoundError(
            f"Supply --weights or put an M5 checkpoint under {folder}"
        )
    return max(files, key=lambda p: int(p.stem.split("_")[-1]))


class Roam:
    def __init__(self, weights, classic=False, m6_map=False, vision="memory"):
        self.m6_map = m6_map
        self.vision = vision
        self.classic = classic
        cp = torch.load(weights, map_location="cpu", weights_only=True)
        self.step = cp["round"]
        cfg = cp["config"]
        self.version = "M8" if cfg.get("m8") else "M6" if cfg.get("m6") else "M5"
        if not (cfg.get("m5") and cp["fpm_active"]):
            raise ValueError("Select M5 weights with active FPM")
        self.device = "cuda:0"
        self.actor, body = load_policy(cp, self.device)
        self.atlas = atlas = make_map(classic, m6_map)
        self.model = m = flat_model(terrain=atlas, ground_plane=False, foot_sensors=self.actor.m8)
        m.opt.iterations = 20
        m.opt.ls_iterations = 50
        self.data = mj.MjData(m)
        self.joints = JointTargets(m, self.device, tgi_pose=cfg["tgi_pose"])
        self.joints.linear_actions = cfg["linear_actions"]
        self.sensor = GpuCourseDepth(
            atlas,
            1,
            self.device,
            replay_capacity=0,
            forward_stride=cfg["forward_stride"],
            representation=cfg["representation"],
            query_layout="tgi",
            fpm_weights=cp["fpm"],
            fpm_online=True,
            btp=body,
            mark_unknown=True,
            query_block=1,
        )
        self.sensor.fpm_active.fill_(True)
        if vision != "memory":
            read = self.sensor.surfaces.read

            def limited_read(refs, xy):
                masked = refs.clone()
                masked[:, int(vision == "latest") :] = -1
                return read(masked, xy)

            self.sensor.surfaces.read = limited_read
        self.history = torch.zeros(1, HISTORY, FRAME, device=self.device)
        self.lag = torch.arange(HISTORY - 1, -1, -1, device=self.device)
        self.episode = torch.zeros(1, dtype=torch.long, device=self.device)
        self.age = torch.zeros_like(self.episode)
        self.tick = 0
        self.speed = 0.45
        self.reset(1, 0, plaza=True)

    def warmup(self):
        # Compile the first depth and policy calls before starting the UI clock.
        self.paused = False
        self.advance({"W"})
        self.reset(1, 0, plaza=True)

    def reset(self, lane, tier, plaza=False):
        self.lane, self.tier = lane, tier
        m, d = self.model, self.data
        mj.mj_resetDataKeyframe(m, d, m.key("init_state").id)
        d.qpos[:3] = [2.5 if plaza else X[tier] + 0.30, Y[lane] + 4, 0.78]
        d.qpos[3:7] = [1, 0, 0, 0]
        self.target = self.joints.default[None].clone()
        d.qpos[7:] = self.target[0].cpu().numpy()
        d.ctrl[:] = self.joints.controls(self.target)[0].cpu().numpy()
        d.qvel[:] = 0
        mj.mj_forward(m, d)
        self.episode.add_(1)
        self.age.zero_()
        self.history.zero_()
        if self.actor.m8:
            self.motion = self.history.new_zeros(1, 5, 10)
            self.load = self.history.new_zeros(1, 2)
            self.load_start = int(m.sensor("left_ground_force").adr[0]) + 2
        self.command = np.zeros(3)
        self.paused = True
        self.fallen = False
        self.distance = 0.0
        self.actual = 0.0

    @torch.no_grad()
    def advance(self, keys):
        if self.fallen or self.paused:
            return
        m, d = self.model, self.data
        old = d.qpos[:2].copy()
        desired = wish(keys, self.speed)
        self.command += np.clip(
            desired - self.command, [-0.025, -0.02, -0.05], [0.025, 0.02, 0.05]
        )
        cmd = torch.as_tensor(self.command, dtype=torch.float32, device=self.device)[
            None
        ]
        raw = torch.as_tensor(
            np.concatenate([d.qpos, d.qvel]), dtype=torch.float32, device=self.device
        )[None]
        obs = proprioception(raw, self.joints.default, self.target)
        self.history = torch.cat((self.history[:, 1:], obs[:, None]), 1)
        scan = self.sensor.observe(raw, self.age, self.episode, self.tick, command=cmd)
        if self.actor.m8:
            from research_a.online.m8 import push
            self.motion = push(self.motion, obs[:, 38:67], self.load)
        mean = self.actor.mean(self.history, self.age[:, None] >= self.lag, cmd, scan,
                               getattr(self, "motion", None))
        self.target = self.joints.targets(self.actor.transform(mean).clamp(-10, 10))
        d.ctrl[:] = self.joints.controls(self.target)[0].cpu().numpy()
        if self.actor.m8:
            loads = np.zeros(2)
            for _ in range(CONTROL_DECIMATION):
                mj.mj_step(m, d)
                loads += np.abs(d.sensordata[self.load_start:self.load_start+4:3])
            self.load.copy_(torch.from_numpy(loads / CONTROL_DECIMATION)[None])
        else:
            mj.mj_step(m, d, nstep=CONTROL_DECIMATION)
        self.age.add_(1)
        self.tick += 1
        self.distance += float(np.linalg.norm(d.qpos[:2] - old))
        self.actual = 0.88 * self.actual + 0.12 * math.hypot(*d.qvel[:2])
        x, y, z = d.qpos[:3]
        self.fallen = bool(
            1 - 2 * np.dot(d.qpos[4:6], d.qpos[4:6]) < 0.65
            or z < 0.43
            or not (0 < x < WIDTH and 0 < y < HEIGHT)
        )


def smoke(sim):
    for mode in ["W", "S", "A", "D", "Q", "E", ""]:
        sim.reset(1, 0, plaza=True)
        sim.paused = False
        origin = sim.data.qpos[:2].copy()
        t = time.monotonic()
        for k in range(150):
            sim.advance(set(mode))
        print(
            mode or "idle",
            sim.data.qpos[:2] - origin,
            yaw_of(sim.data.qpos),
            sim.fallen,
            (time.monotonic() - t) / 150,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--verify-ui", action="store_true")
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--classic", action="store_true")
    maps.add_argument("--m6-map", action="store_true")
    parser.add_argument(
        "--vision", choices=("memory", "latest", "blind"), default="memory"
    )
    args = parser.parse_args()
    sim = Roam(args.weights or latest(), args.classic, args.m6_map, args.vision)
    sim.warmup()
    if args.smoke:
        smoke(sim)
    else:
        from scripts.online.roam_view import run

        run(sim, args.preview, args.verify_ui)


if __name__ == "__main__":
    main()
