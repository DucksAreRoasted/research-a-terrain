"""Independent PPO comparison with a frozen E6 backbone and paired stair observations."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from research_a.models.rollout import unpack
from research_a.online.collector import ColdActor, proprioception
from research_a.online.replay import FRAME, HISTORY
from research_a.online.staircase import Staircase, StaircaseG1, StairGeometry, steering
from research_a.perception.frames import heading
from research_a.perception.observations import PELVIS_GRID
from research_a.perception.pstm_batch import DepthBank, prepared_depth
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.robots.g1 import CONTROL_DT
from research_a.simulation.sensors import CAMERA_HZ, MOUNT, MujocoCamera, camera_rays
from scripts.online.train_staircase import (
    COURSE_STEERING,
    EVAL_SEEDS,
    observation,
    task_reward,
)

HISTORY_STEPS = 74
CAMERA_STEPS = round(1 / (CAMERA_HZ * CONTROL_DT))
TERRAIN_FEATURES = 2 * PELVIS_GRID.shape[0] * PELVIS_GRID.shape[1]
PPO_CLIP = 0.2
GAMMA, GAE_LAMBDA = 0.99, 0.95
EXPLORATION_STD = 0.16


class OnlineStairDepth:
    def __init__(self, terrain, n, device):
        scene = mujoco.MjSpec()
        scene.worldbody.add_geom(
            name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05]
        )
        terrain.add_to(scene)
        self.rays = camera_rays()
        self.camera = MujocoCamera(scene.compile(), self.rays)
        mujoco.mj_forward(self.camera.model, self.camera.data)
        self.device = str(device)
        self.maps = [None] * n
        self.episodes = [None] * n
        self.bank = None
        self.frames_rendered = 0
        self.query_count = self.valid_count = 0
        self.seconds = 0.0

    def features(self, poses, steps, episodes, tick):
        start = perf_counter()
        pose_rows = poses.detach().cpu().numpy()
        local_steps, generations = steps.tolist(), episodes.tolist()
        xy = []
        refresh = False
        for i, (pose, step, episode) in enumerate(
            zip(pose_rows, local_steps, generations, strict=True)
        ):
            rotation, basis = heading(pose)
            xy.append(PELVIS_GRID @ basis + pose[:2])
            reset = self.episodes[i] != episode
            if reset:
                self.maps[i] = ShortTerrainMap(
                    HISTORY_STEPS, device=self.device, register_vertical=False
                )
                self.episodes[i] = episode
            mapper = self.maps[i]
            if reset or (step % CAMERA_STEPS == 0 and mapper.last_step != tick):
                depth = self.camera.capture_at(pose[:3], rotation)
                points = organized_points(self.rays, depth, MOUNT)
                mapper.ingest(
                    points, pose[:3], rotation, basis, tick * CONTROL_DT, tick
                )
                self.frames_rendered += 1
                refresh = True

        if refresh:
            records = []
            self.ids = []
            for mapper in self.maps:
                frames = prepared_depth(mapper)
                self.ids.append(tuple(range(len(records), len(records) + len(frames))))
                records.extend(frames)
            self.bank = DepthBank(records, self.device)
        windows = [
            tuple(i for i in row if tick - self.bank.records[i].tick <= HISTORY_STEPS)
            for row in self.ids
        ]
        query = self.bank.queries(
            windows, np.full(len(xy), tick, dtype=np.int32), np.stack(xy)
        )
        query.launch()
        z = query.height.numpy()
        valid = np.isfinite(z)
        measured = np.where(valid, z, 0.0)
        mean = measured.sum(axis=1, keepdims=True) / valid.sum(
            axis=1, keepdims=True
        ).clip(1)
        features = np.concatenate(
            (np.where(valid, (measured - mean) * 10, 0), valid.astype(np.float32) - 1),
            axis=1,
        )
        self.query_count += valid.size
        self.valid_count += int(valid.sum())
        self.seconds += perf_counter() - start
        return torch.as_tensor(features, dtype=torch.float32, device=poses.device)


class ResidualPPO(nn.Module):
    """Only the new Actor residual and Critic are optimized."""

    def __init__(self):
        super().__init__()
        inputs = HISTORY * (FRAME + 1) + 3 + TERRAIN_FEATURES
        self.residual = nn.Sequential(
            nn.Linear(inputs, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 29),
        )
        self.critic = nn.Sequential(
            nn.Linear(inputs, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def outputs(self, features, base_action):
        return base_action + self.residual(features), self.critic(features).squeeze(1)


class StairRollout:
    def __init__(self, n, config, base, mode, seed):
        terrain = Staircase()
        self.env = StaircaseG1(n, terrain, config, track_treads=True)
        self.geo = StairGeometry(self.env.model, self.env.device, terrain)
        self.base = base
        self.sensor = (
            OnlineStairDepth(terrain, n, self.env.device) if mode == "depth" else None
        )
        self.history = self.env.qpos.new_zeros(n, HISTORY, FRAME)
        self.lag = torch.arange(HISTORY - 1, -1, -1, device=self.env.device)
        self.nominal = self.env.qpos.new_tensor([[0.45, 0, 0]]).expand(n, 3)
        self.rng = torch.Generator(device=self.env.device).manual_seed(seed)
        self.tick = 0

    @torch.no_grad()
    def reset_training(self, indices):
        e = self.env
        e.reset(indices)
        self.history[indices] = 0
        random = torch.rand((len(indices), 2), device=e.device, generator=self.rng)
        level = (random[:, 1] * 4).floor()
        x = torch.where(random[:, 0] < 0.55, -0.60, (level + 0.35) * e.terrain.tread)
        e.qpos[indices, 0] = x
        e.qpos[indices, 2] += e.terrain.height(e.qpos[indices, :2])
        e.tread_progress.ordered[indices] = torch.where(x < 0, 0, level).long()

    @torch.no_grad()
    def perturb_evaluation(self):
        self.env.qvel[:, :2] = 0.01 * torch.randn(
            (self.env.num_envs, 2), device=self.env.device, generator=self.rng
        )

    @torch.no_grad()
    def observe(self):
        e = self.env
        raw = e.state()
        state = unpack(raw)
        previous = e.joints.from_controls(e.ctrl)
        history_frame = proprioception(raw, e.joints.default, previous)
        self.history = torch.cat((self.history[:, 1:], history_frame[:, None]), dim=1)
        mask = e.steps[:, None] >= self.lag
        cmd = steering(state, self.nominal, **COURSE_STEERING)
        if self.sensor is not None:
            terrain = self.sensor.features(raw[:, :7], e.steps, e.episode, self.tick)
        else:
            terrain = observation(self.geo, state)
        flat = self.base.norm(self.history, mask, cmd)
        return torch.cat((flat, terrain), 1), self.base.net(flat), state, previous

    @torch.no_grad()
    def step(self, action, before, previous):
        e = self.env
        prior = e.tread_progress.ordered.clone()
        raw, target, fell, limit, force, events = e.step(
            self.base.transform(action).clamp(-10, 10)
        )
        outside = e.lateral_exit
        ordered = e.tread_progress.ordered
        done = fell | outside | limit
        passed = (
            limit
            & (raw[:, 0] >= e.terrain.finish + 0.15)
            & (ordered == e.terrain.count)
        )
        reward, _ = task_reward(
            self.geo,
            before,
            unpack(raw),
            self.nominal,
            force,
            events[:, 0].float(),
            target,
            previous,
        )
        reward += 0.20 * (ordered - prior) + 0.50 * passed - 0.20 * (fell | outside)
        self.tick += 1
        return reward, done, passed, fell, outside, ordered


def advantages(rewards, ends, values, bootstrap):
    following = torch.cat((values[1:], bootstrap[None]), dim=0)
    alive = (~ends).to(values.dtype)
    delta = rewards + GAMMA * alive * following - values
    total = torch.zeros_like(bootstrap)
    result = []
    for one, mask in zip(reversed(delta), reversed(alive), strict=True):
        total = one + GAMMA * GAE_LAMBDA * mask * total
        result.append(total)
    return torch.stack(result[::-1])


class Experiment:
    def __init__(self, rollout, model, args):
        self.roll = rollout
        self.model = model
        self.opts = torch.optim.Adam(model.parameters(), lr=args.lr)
        self.epochs, self.minibatch = args.epochs, args.minibatch
        self.round_steps = args.steps
        self.updates = 0
        self.roll.reset_training(
            torch.arange(rollout.env.num_envs, device=rollout.env.device)
        )
        self.current = self.roll.observe()

    def update(self):
        rollout = self.roll
        data = []
        completed = passed_total = 0
        with torch.no_grad():
            for _ in range(self.round_steps):
                features, base_action, state, previous = self.current
                mean, value = self.model.outputs(features, base_action)
                noise = torch.randn(
                    mean.shape, device=mean.device, generator=rollout.rng
                )
                action = mean + EXPLORATION_STD * noise
                logp = Normal(mean, EXPLORATION_STD).log_prob(action).sum(1)
                reward, done, passed, *_ = rollout.step(action, state, previous)
                data.append((features, base_action, action, logp, reward, done, value))
                completed += int(done.sum().item())
                passed_total += int(passed.sum().item())
                indices = done.nonzero().flatten()
                if len(indices):
                    rollout.reset_training(indices)
                self.current = rollout.observe()
            features, base_action, action, logp, rewards, ends, values = map(
                torch.stack, zip(*data, strict=True)
            )
            bootstrap = self.model.critic(self.current[0]).squeeze(1)
            adv = advantages(rewards, ends, values, bootstrap)
            returns = (adv + values).flatten()
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)

        batch = [x.flatten(0, 1) for x in (features, base_action, action, logp, adv)]
        loss = None
        for _ in range(self.epochs):
            order = torch.randperm(
                returns.numel(), device=returns.device, generator=rollout.rng
            )
            for ids in order.split(self.minibatch):
                x, b, a, p, weight = (item[ids] for item in batch)
                mean, value = self.model.outputs(x, b)
                ratio = (Normal(mean, EXPLORATION_STD).log_prob(a).sum(1) - p).exp()
                objective = torch.minimum(
                    ratio * weight, ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP) * weight
                )
                loss = -objective.mean() + 0.5 * (value - returns[ids]).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss")
                self.opts.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 0.5, error_if_nonfinite=True
                )
                self.opts.step()
                self.updates += 1
        return {
            "loss": float(loss.detach()),
            "mean_reward": float(rewards.mean()),
            "training_terminals": completed,
            "training_completions": passed_total,
            "optimizer_steps": self.updates,
        }


@torch.no_grad()
def evaluate(model, base, config, mode, seed, episodes=24, max_steps=450):
    roll = StairRollout(episodes, config, base, mode, seed)
    roll.env.max_steps = max_steps
    roll.perturb_evaluation()
    device = roll.env.device
    active = torch.ones(episodes, dtype=torch.bool, device=device)
    pass_mask, fall_mask, exit_mask = (torch.zeros_like(active) for _ in range(3))
    level = torch.zeros_like(roll.env.steps)
    max_x = roll.env.qpos[:, 0].clone()
    for _ in range(max_steps):
        x, b, state, previous = roll.observe()
        mean, _ = model.outputs(x, b)
        _, done, passed, fell, outside, ordered = roll.step(mean, state, previous)
        pass_mask |= active & passed
        fall_mask |= active & fell
        exit_mask |= active & outside
        level = torch.where(active, ordered, level)
        max_x = torch.where(active, torch.maximum(max_x, roll.env.qpos[:, 0]), max_x)
        active &= ~done
        if not active.any():
            break
    out = {
        "seed": seed,
        "episodes": episodes,
        "passed": int(pass_mask.sum()),
        "falls": int(fall_mask.sum()),
        "lateral_exits": int(exit_mask.sum()),
        "reached_in_order": [int((level >= i).sum()) for i in range(1, 6)],
        "mean_farthest_x_m": float(max_x.mean()),
        "per_episode": [
            {
                "episode": i,
                "passed": ok,
                "fell": fell,
                "lateral_exit": exited,
                "highest_tread": top,
                "farthest_x_m": far,
            }
            for i, (ok, fell, exited, top, far) in enumerate(
                zip(
                    pass_mask.tolist(),
                    fall_mask.tolist(),
                    exit_mask.tolist(),
                    level.tolist(),
                    max_x.tolist(),
                    strict=True,
                )
            )
        ],
    }
    if roll.sensor is not None:
        out.update(sensor_metrics(roll.sensor))
    return out


def sensor_metrics(sensor):
    return {
        "depth_frames": sensor.frames_rendered,
        "depth_query_seconds": sensor.seconds,
        "observed_fraction": sensor.valid_count / sensor.query_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Frozen E6 flat EMA")
    parser.add_argument("output", type=Path)
    parser.add_argument("--observation", choices=("truth", "depth"), required=True)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-episodes", type=int, default=24)
    parser.add_argument("--eval-steps", type=int, default=450)
    args = parser.parse_args()
    if (
        min(
            args.envs,
            args.rounds,
            args.steps,
            args.epochs,
            args.minibatch,
            args.eval_episodes,
            args.eval_steps,
        )
        <= 0
    ):
        parser.error("Batch sizes and run lengths must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    input_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    checkpoint = torch.load(
        args.checkpoint, weights_only=True, mmap=True, map_location="cpu"
    )
    config = checkpoint["config"]
    torch.manual_seed(213)
    base = ColdActor(config=config).cuda().eval().requires_grad_(False)
    base.load_state_dict(checkpoint["policy"]["ema"])
    model = ResidualPPO().cuda()
    params = {
        **vars(args),
        "checkpoint": str(args.checkpoint),
        "output": str(args.output),
        "checkpoint_sha256": input_hash,
        "training_seed": 213,
        "eval_seeds": EVAL_SEEDS,
        "history_frames": HISTORY,
        "steering": COURSE_STEERING,
        "ppo_clip": PPO_CLIP,
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "fixed_action_std": EXPLORATION_STD,
        "world_model_loaded": False,
        "course": "five 6 cm steps with 32 cm treads",
        "optics": "terrain geometry raycasting using simulated pose at 10 Hz",
        "depth_history_s": 1.5,
        "max_triangle_span_m": 0.05,
        "vertex_radius_m": 0.012,
    }
    (args.output / "config.json").write_text(json.dumps(params, indent=2) + "\n")
    results = []

    def score(stage):
        for seed in EVAL_SEEDS:
            row = {
                "stage": stage,
                **evaluate(
                    model,
                    base,
                    config,
                    args.observation,
                    seed,
                    args.eval_episodes,
                    args.eval_steps,
                ),
            }
            results.append(row)
            print(
                json.dumps({k: v for k, v in row.items() if k != "per_episode"}),
                flush=True,
            )
        (args.output / "evaluations.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )

    score("before_training")
    roll = StairRollout(args.envs, config, base, args.observation, 213)
    experiment = Experiment(roll, model, args)
    start = perf_counter()
    for i in range(1, args.rounds + 1):
        row = experiment.update()
        if i % 20 == 0 or i == args.rounds:
            row.update(
                round=i,
                training_s=perf_counter() - start,
                physics_transitions=i * args.steps * args.envs,
            )
            if roll.sensor is not None:
                row.update(sensor_metrics(roll.sensor))
            print(json.dumps(row), flush=True)
    assert all(
        torch.equal(base.state_dict()[name].cpu(), tensor)
        for name, tensor in checkpoint["policy"]["ema"].items()
    )
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == input_hash
    torch.save(
        {"independent_ppo": model.state_dict(), "config": params},
        args.output / "ppo.pt",
    )
    score("after_training")


if __name__ == "__main__":
    main()
