"""Recollect D8500 training-style replay with frozen actor and FPM; snapshot causal uniform draws."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import heading, unpack
from research_a.online.collector import Collector
from research_a.online.continuous_course import expand_specs
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)
from scripts.online.tri_factor import SHA, load


def missing(geo, reward, raw):
    foot, orient = geo.feet(unpack(raw))[:2]
    xy = foot[..., None, :2] + reward.grid @ heading(orient)[..., :2, :2].mT
    nearest = reward.sample(xy)[1]
    k = reward.grid.shape[0] // 2
    rel = (nearest - nearest[..., k : k + 1]).clamp(-1, 1)
    return ((rel.abs() - 0.03) / 0.01).sigmoid().mean(-1)


@torch.no_grad()
def collect(path, out, seed, n, probe=None, *, observer=None):
    cp, actor = load(path)
    cfg = cp["config"]
    run = cp["run"]
    actor.load_state_dict(cp["actor"])
    row = next(
        json.loads(line)
        for line in (path.parent / "metrics.jsonl").open()
        if json.loads(line).get("round") == 8500
    )
    assert (
        run["start_sampling"] == "uniform"
        and row["gait_unlocked"]
        and not row["actor_support_draws"]
    )
    specs = expand_specs(
        stage_specs(
            "D",
            "train",
            run["train_rows"],
            run["variants"],
            box_layout=run["box_layout"],
        ),
        center_first=run["box_center_first"],
    )
    atlas = TerrainCourse(specs, pit_floor=True)
    assert atlas.replay_geometry() == run["replay_geometry"]
    protocol = {
        "sha256": SHA,
        "seed": seed,
        "worlds": n,
        "ticks": 1400,
        "replay_capacity": 200,
        "snapshot_stops": list(range(350, 1301, 50)),
        "actor": "actor",
        "fpm_round": cp["fpm_round"],
        "imagined": probe is not None,
        "training": {
            k: run[k]
            for k in (
                "envs",
                "actor_batch",
                "start_sampling",
                "actor_horizon",
                "touchdown_delay",
                "physical_noise",
                "imag_noise",
                "sensor_noise",
                "train_rows",
                "box_layout",
                "support_replay",
                "support_from",
            )
        },
        "log": {
            k: row[k]
            for k in (
                "round",
                "course_levels",
                "gait_unlocked",
                "actor_support_draws",
                "touchdown_event_fraction",
                "collection_fpm_version",
                "imagination_fpm_version",
            )
        },
        "scene_sha256": run["replay_geometry"]["scene_sha256"],
        "rays_sha256": run["replay_geometry"]["rays_sha256"],
    }
    (out / f"{seed}.json").write_text(json.dumps(protocol, indent=2) + "\n")
    e = TerrainG1(
        n, cfg, atlas, max_steps=run["episode_steps"], training=True, seed=seed
    )
    e.curriculum.unlocked = True
    e.curriculum.current.copy_(torch.tensor(row["course_levels"], device=e.device))
    e.reset()
    geo = CourseGeometry(e.model, e.device, e.surface)
    sensor = GpuCourseDepth(
        atlas,
        n,
        e.device,
        actor_batch=2048 if probe else 0,
        horizon=getattr(probe, "horizon", 64) if probe else 32,
        forward_stride=cfg["forward_stride"],
        cache_frames=run["depth_cache_frames"],
        query_block=run["fpm_query_block"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(True)
    sensor.enable_noise(n, seed + 3021)
    sensor.record_windows = True
    c = Collector(e, actor, seed=seed + 1, course=geo, depth=sensor)
    if probe:
        probe.setup(cp, actor, geo, e, atlas, seed)
    if observer is not None:
        observer.attach(e, geo, cp, atlas)
    replay = c.replay
    rng = torch.Generator(device=e.device).manual_seed(seed + 10001)
    chunks = []
    draws = []
    for stop in range(50, 1401, 50):
        c.collect(50, policy_version=row["actor_updates"], update_norm=False)
        slots = torch.arange(stop - 50, stop, device=e.device) % replay.capacity
        block = {
            k: replay.data[k][slots]
            for k in [
                "episode",
                "step",
                "tile",
                "contact",
                "next_contact",
                "load",
                "fallen",
                "timeout",
                "command",
                "terrain_observation",
                "impulse_velocity",
            ]
        }
        raw = replay.data["next_state"][slots].flatten(0, 1)
        block["missing"] = torch.cat(
            [missing(geo, e.feedback_reward, r) for r in raw.split(1024)]
        ).reshape(50, n, 2)
        block["velocity"] = replay.data["state"][slots, :, 36:39]
        if observer is not None:
            block.update(observer.read(replay, slots))
        chunks.append({k: v.cpu().numpy() for k, v in block.items()})
        if 350 <= stop <= 1300:
            t, env = replay.sample_indices(
                run["actor_batch"], generator=rng, starts_only=True
            )
            if probe:
                probe(c, t, env, stop)
            draws.append(
                torch.stack([torch.full_like(t, stop), t, env], 1).cpu().numpy()
            )
        print(seed, stop, e.curriculum.current.tolist(), flush=True)
        if e.curriculum.current.tolist() != row["course_levels"]:
            raise ValueError("Curriculum changed")
    result = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    np.savez_compressed(
        out / f"{seed}.npz",
        **result,
        draws=np.stack(draws),
        families=np.array([cfg.kind for _, cfg in atlas.specs]),
        sha=SHA,
        seed=seed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--worlds", type=int, default=192)
    p.add_argument("--seeds", nargs="+", type=int, default=[707, 808])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        torch.manual_seed(seed)
        collect(args.checkpoint, args.out, seed, args.worlds)
