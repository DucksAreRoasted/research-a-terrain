"""Resume only at published round boundaries. Re-render deterministic camera frames."""

import random

import numpy as np
import torch
import warp as wp

ENV = (
    "qpos",
    "qvel",
    "ctrl",
    "time",
    "steps",
    "episode",
    "tile",
    "origins",
    "assignment",
    "spawn_xy",
    "travel_heading",
    "command_distance",
    "speed_error",
)
COLLECTOR = ("history", "command", "active", "heading_target")
COUNTERS = (
    "physical_exposures",
    "imagined_exposures",
    "paired_starts",
    "rebuilt_exposures",
    "cache_requests",
    "cache_misses",
    "missing_history",
    "protected_exposures",
)


def take(obj, names):
    return {k: getattr(obj, k).detach().cpu().clone() for k in names}


def restore(obj, values):
    for k, v in values.items():
        getattr(obj, k).copy_(v)


def camera_state(depth):
    state = dict(
        coverage=depth.coverage.cpu(), counts={k: getattr(depth, k) for k in COUNTERS}
    )
    if depth.truth_map is not None:
        return state
    rows, cols = (depth.ticks >= 0).nonzero(as_tuple=True)
    state.update(
        sequence=depth.sequence.cpu(),
        rows=rows.cpu(),
        cols=cols.cpu(),
        archive={
            k: getattr(depth, k)[rows, cols].cpu()
            for k in ("ticks", "episodes", "slot_at", "position_at", "rotation_at")
        },
    )
    return state


@torch.no_grad()
def restore_camera(depth, state):
    depth.coverage.copy_(state["coverage"])
    for k, v in state["counts"].items():
        setattr(depth, k, v)
    if depth.truth_map is not None:
        return
    device = depth.ticks.device
    depth.sequence.copy_(state["sequence"])
    rows, cols = state["rows"].to(device), state["cols"].to(device)
    depth.ticks.fill_(-1)
    depth.episodes.fill_(-1)
    for k, v in state["archive"].items():
        getattr(depth, k)[rows, cols] = v.to(device)
    ticks = depth.ticks[rows, cols]
    slots = depth.slot_at[rows, cols].long()
    depth.slot_ticks.fill_(-1)
    depth.slot_episodes.fill_(-1)
    depth.slot_ticks.scatter_reduce_(0, slots, ticks, reduce="amax")
    live = depth.slot_ticks[slots] == ticks
    rows, cols, slots = rows[live], cols[live], slots[live]
    depth.slot_episodes[slots] = depth.episodes[rows, cols]
    depth.surfaces.write(
        slots.int(), depth.position_at[rows, cols], depth.rotation_at[rows, cols],
        keys=depth.camera_keys(rows, depth.ticks[rows, cols])
    )


def snapshot(collector, trainer, generators, wm_updates, actor_updates):
    e = collector.env
    r = collector.replay
    if collector.depth.collection_pending:
        raise RuntimeError("Cannot save unpublished simulation ticks")
    # Before wrap only a prefix is initialized. After wrap keep physical slot order.
    n = min(r.count, r.capacity)
    numpy_state = np.random.get_state()
    return dict(
        **({"recovery_starts": e.recovery_starts.state_dict()} if getattr(e, "recovery_starts", None) is not None else {}),
        version=1,
        wm_updates=wm_updates,
        actor_updates=actor_updates,
        env=take(e, ENV + (("velocity_goal",) if getattr(e, "unified_c", False) else ())),
        **({"cold": take(e.cold, ("explore", "goal", "next_push"))}
           if getattr(e, "cold", None) is not None else {}),
        draw=[v.cpu() for v in e.draw],
        warmstart=wp.to_torch(e.sim.wp_data.qacc_warmstart).cpu(),
        collector=take(collector, COLLECTOR),
        **({"landing_exploration": collector.landing_exploration.state_dict()}
           if collector.landing_exploration is not None else {}),
        camera=camera_state(collector.depth),
        replay=dict(
            capacity=r.capacity,
            count=r.count,
            generation=r.generation.cpu(),
            data={k: v[:n].cpu() for k, v in r.data.items()},
        ),
        labels=None
        if trainer.starts is None
        else take(trainer, ("starts", "envs", "labels")),
        generators={k: g.get_state() for k, g in generators.items()},
        python=random.getstate(),
        numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(e.device),
    )


@torch.no_grad()
def resume(checkpoint, collector, policy, trainer, wm_opts, generators):
    state = checkpoint["restart"]
    e = collector.env
    r = collector.replay
    saved = state["replay"]
    if state["version"] != 1 or saved["capacity"] != r.capacity:
        raise ValueError("Incompatible restart format or replay capacity")
    for obj, key in (
        (collector.actor, "actor"),
        (policy.ema, "ema"),
        (policy.critic, "critic"),
        (policy.wm, "model"),
        (trainer.predictor, "fpm"),
        (trainer.optimizer, "fpm_optimizer"),
        (policy.critic_opt, "critic_optimizer"),
    ):
        obj.load_state_dict(checkpoint[key])
    for opts, key in (
        (wm_opts, "wm_optimizers"),
        (policy.actor_opts, "actor_optimizers"),
    ):
        for opt, values in zip(opts, checkpoint[key], strict=True):
            opt.load_state_dict(values)
    if state["labels"] is not None:
        for k, v in state["labels"].items():
            setattr(trainer, k, v.to(e.device))
    restore(e, state["env"])
    if getattr(e, "cold", None) is not None:
        restore(e.cold, state["cold"])
    for dst, src in zip(e.draw, state["draw"], strict=True):
        dst.copy_(src)
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(state["warmstart"])
    e.curriculum.load_state_dict(checkpoint["continuous_state"])
    restore(collector, state["collector"])
    if collector.landing_exploration is not None:
        collector.landing_exploration.load_state_dict(state["landing_exploration"])
    r.count = saved["count"]
    r.generation.copy_(saved["generation"])
    for k, v in saved["data"].items():
        r.data[k] = torch.empty(
            (r.capacity, *v.shape[1:]), device=e.device, dtype=v.dtype
        )
        r.data[k][: len(v)].copy_(v)
    restore_camera(collector.depth, state["camera"])
    for k, g in generators.items():
        g.set_state(state["generators"][k])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], e.device)
    return state["wm_updates"], state["actor_updates"]


def cold_pilot_state(state, size, cache_frames):
    """Retain leading worlds so PSTM slot IDs and replay world IDs stay valid."""
    n = len(state["warmstart"])
    if not 0 < size <= n or state["version"] != 1:
        raise ValueError("Invalid cold pilot size or restart version")
    if "recovery_starts" in state or "landing_exploration" in state:
        raise ValueError("Unsupported extra per-world pilot state")

    def prefix(v, axis=0):
        if v.shape[axis] != n:
            raise ValueError("Inconsistent restart world dimension")
        return v.narrow(axis, 0, size)

    out = state.copy()
    for key in ("env", "cold", "collector"):
        out[key] = {k: prefix(v) for k, v in state[key].items()}
    out["draw"] = [prefix(v) for v in state["draw"]]
    out["warmstart"] = prefix(state["warmstart"])
    replay = state["replay"]
    out["replay"] = {**replay, "data": {k: prefix(v, 1) for k, v in replay["data"].items()}}
    labels = state["labels"]
    if labels is not None:
        keep = labels["envs"] < size
        out["labels"] = {k: v[keep] for k, v in labels.items()}
    camera = state["camera"]
    if "rows" in camera:
        keep = camera["rows"] < size
        archive = {k: v[keep] for k, v in camera["archive"].items()}
        rows = camera["rows"][keep]
        if not torch.equal(archive["slot_at"].long() // cache_frames, rows):
            raise ValueError("Camera slots disagree with pilot world IDs")
        out["camera"] = {
            **camera, "sequence": prefix(camera["sequence"]),
            "rows": rows, "cols": camera["cols"][keep], "archive": archive,
        }
    return out
