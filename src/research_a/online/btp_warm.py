"""Weight-only continuation of an online BTP run with a fresh physical replay."""
import json
from pathlib import Path

import torch


def read_weights(filename, run):
    path = Path(filename)
    state = torch.load(path, map_location="cpu", weights_only=True)
    step = state["round"]
    if not (state.get("weights_only") and state["config"].get("btp")
            and state.get("fpm_active") and state["fpm_round"] == step
            and run["fpm_bootstrap"] < step < run["rounds"]):
        raise ValueError("Expected active BTP/FPM weights before the final round")
    saved = state["run"]
    if saved.get("representation", "H") != run.get("representation", "H"):
        raise ValueError("BTP warm start requires matching depth representation")
    for key in ("envs", "seed", "replay_geometry", "actor_batch", "batch", "wm_updates",
                "actor_horizon", "critic_epochs", "fpm_batch", "fpm_steps", "box_layout",
                "sensor_noise", "support_replay", "wm_lr", "actor_lr", "critic_lr",
                "actor_history", "replay_history", "depth_cache_frames", "amp"):
        # Weights carry no frame slots. A larger HC ring stores extra replay
        # exposures without extending the fixed 40-frame actor history.
        if (key == "depth_cache_frames" and run.get("representation") == "HC"
                and run[key] >= saved[key] >= 40):
            continue
        if run.get("m8_pilot") and key in ("envs", "batch", "actor_batch", "fpm_batch") and run[key] <= saved[key]:
            continue
        if key == "actor_batch" and run.get("m6") and 1024 <= run[key] <= saved[key]:
            continue
        if key == "replay_geometry" and run.get("m6") and saved.get("m5") and not saved.get("m6"):
            from research_a.online.terrain_course import TerrainCourse, stage_specs
            from research_a.online.continuous_course import expand_specs
            parent = stage_specs(run["transfer_stage"], "train", run["train_rows"],
                                 run["variants"], box_layout=run["box_layout"], m5=True)
            if TerrainCourse(expand_specs(parent), pit_floor=run["pit_floor"]).replay_geometry() != saved[key]:
                raise ValueError("M6 parent scene or calibration mismatch")
            continue
        if key == "replay_geometry" and run.get("m5") and not saved.get("m5"):
            # Only a weight transfer may change the box tile. Verify the full
            # parent atlas including camera calibration before fresh collection.
            from research_a.online.terrain_course import TerrainCourse, stage_specs
            from research_a.online.continuous_course import expand_specs
            legacy = stage_specs(run["transfer_stage"], "train", run["train_rows"],
                                 run["variants"], box_layout=run["box_layout"])
            old = TerrainCourse(expand_specs(legacy), pit_floor=run["pit_floor"])
            if old.replay_geometry() != saved[key]:
                raise ValueError("M5 parent scene or calibration mismatch")
            continue
        if saved[key] != run[key]:
            raise ValueError(f"BTP warm start requires matching {key}")
    with path.with_name("metrics.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["round"] == step:
                break
        else:
            raise ValueError("No metrics for BTP weights")
    if not row["fpm_active"] or row["wm_updates"] != step * run["wm_updates"]:
        raise ValueError("BTP training counters disagree")
    return state, row


def restore_course(env, row):
    c = env.curriculum
    levels = c.current.new_tensor(row["course_levels"])
    if levels.shape != c.current.shape or not ((levels >= 0) & (levels < c.tiles.shape[1])).all():
        raise ValueError("Invalid BTP course levels")
    c.current.copy_(levels)
    c.unlocked = row["gait_unlocked"]
    c.partial_totals = True
    env.reset()


def restore_networks(state, model, policy, depth):
    modules = dict(model=model, actor=policy.actor, ema=policy.ema, critic=policy.critic,
                   fpm=depth.predictor, btp=depth.btp)
    for name, module in modules.items():
        saved = state[name]
        if name=="model" and hasattr(module,"support_head") and not state["config"].get("wm_multi_support"):
            # This is the only new submodule when transferring M6 to M7.2.
            saved = {**{"support_head."+k:v.cpu() for k,v in module.support_head.state_dict().items()}, **saved}
        module.load_state_dict(saved, strict=True)
        for key, value in module.state_dict().items():
            torch.testing.assert_close(value.cpu(), saved[key], rtol=0, atol=0)
