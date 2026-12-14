"""Exchange frozen controllers after verified landings, retaining the physical and camera prefix."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
import warp as wp
from evaluate_gait_forks import place_recovery, recovery_rows
from evaluate_pstm_holdout import holdout_sensor
from probe_flat_exploration import setup
from summarize_transfer import checkpoint_sha256

from research_a.models.rollout import unpack
from research_a.online.continuous_course import scaled_spec
from research_a.online.low_step import StepActor
from research_a.online.terrain_course import HALF_WIDTH, TerrainCourse, stage_specs


def digest(*parts):
    h = hashlib.sha256()
    for t in parts:
        h.update(t.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class PolicyPair:
    """Present one selected policy mean to the unchanged physical collector."""

    def __init__(self, collector, geo, control, fast_first, switch):
        self.collector = collector
        self.base = collector.actor
        self.fast = StepActor(control["config"]).to(collector.env.device).eval()
        self.fast.load_state_dict(control["ema"])
        self.sensor = holdout_sensor(control, collector.env, geo)
        self.fast_first = fast_first
        self.switch = switch
        self.inputs = {}
        self.first_targets = None
        if not (
            self.fast.linear_actions == self.base.linear_actions
            and self.fast.tgi_optim == self.base.tgi_optim
        ):
            raise ValueError(
                "A shared action transform and physical noise law are required"
            )

    def __getattr__(self, name):
        return getattr(self.base, name)

    def mean(self, history, mask, command, base_scan):
        c = self.collector
        tick = c.replay.count
        raw = c.env.state()
        scan = self.sensor.observe(raw, c.env.steps, c.env.episode, tick)
        fast = self.fast.mean(history, mask, command, scan)
        base = self.base.mean(history, mask, command, base_scan)
        if tick in (0, 5, 10, 20):
            self.inputs[tick] = digest(
                raw, c.env.ctrl, history, mask, command, scan, base_scan, fast, base
            )
        if tick == 0:
            self.first_targets = [
                c.env.joints.targets(self.base.transform(x).clamp(-10, 10)).cpu()
                for x in (base, fast)
            ]
        use_fast = (tick < self.switch) == self.fast_first
        if torch.is_tensor(use_fast):
            return torch.where(use_fast[:, None], fast, base)
        return fast if use_fast else base


def buffers(c):
    e = c.env
    return (
        e.qpos,
        e.qvel,
        e.ctrl,
        wp.to_torch(e.sim.wp_data.qacc_warmstart),
        e.foot_forces,
        c.active,
        c.history,
    )


def endpoints(c, bank, rows, targets):
    d = c.replay.data
    idx = torch.arange(c.env.num_envs, device=c.env.device)
    ticks = (d["episode"] == d["episode"][:1]).sum(0) - 1
    state = d["next_state"][ticks, idx]
    reasons = {}
    fall = c.env.feedback_reward.termination(unpack(state), soft=False, reasons=reasons)
    local = state[:, :2] - c.env.origins[:, :2]
    exited = (local[:, 0] < 0) | ((local[:, 1] - 4).abs() > HALF_WIDTH)
    assert torch.equal(fall | exited, d["fallen"][ticks, idx])
    foot = bank["states"]["foot"].to(idx.device)
    for i, row in enumerate(rows):
        row["exit"] = bool(exited[i])
        row["termination_reasons"] = [name for name, flag in reasons.items() if flag[i]]
        row["trace"] = []
        for tick in (0, 2, 4, 9, 19):
            if tick > ticks[i]:
                continue
            actual = d["next_state"][tick, i]
            tilt = torch.rad2deg(
                torch.acos((1 - 2 * actual[4:6].square().sum()).clamp(-1, 1))
            )
            load = d["foot_force"][tick, i, :, 2]
            row["trace"].append(
                {
                    "tick": tick + 1,
                    "tilt_deg": float(tilt),
                    "z_m": float(actual[2]),
                    "landed_load_n": float(load[foot[i]]),
                    "other_load_n": float(load[1 - foot[i]]),
                    "vx_m_s": float(actual[36]),
                }
            )
        row["initial_mean_targets_rad"] = {
            k: target[i].tolist()
            for k, target in zip(("recovery", "FastD"), targets, strict=True)
        }


def report(rows):
    return {
        "states": len(rows),
        "alive_1s": sum(r["50"]["survived"] for r in rows),
        "alive_2s": sum(r["100"]["survived"] for r in rows),
        "walk_5s": sum(r["250"]["walk_with_verified_step"] for r in rows),
        "opposite_step": sum(r["verified_opposite_tick"] is not None for r in rows),
        "terminal_counts": dict(
            Counter(
                "+".join(r["termination_reasons"] + (["exit"] if r["exit"] else []))
                or "horizon"
                for r in rows
            )
        ),
    }


@torch.no_grad()
def run(learner, fast, atlas, bank, seed, fast_first, switch, prefix, *, center=False):
    torch.manual_seed(seed)
    c, geo, _ = setup(
        learner,
        learner,
        atlas,
        seed,
        len(bank["states"]["world"]),
        False,
        amplitude=0.08,
    )
    if center:
        c.env.qpos[:, 0] = c.env.origins[:, 0] + 3.0
    initial = place_recovery(c, bank, seed)
    policy = PolicyPair(c, geo, fast, fast_first, switch)
    c.actor = policy
    # A pure arm supplies actual measured transitions. Rebuild both cameras from
    # those frames, then continue with the integration state and RNG at handoff.
    if switch == 250:
        for tick in range(21):
            saved = {
                "physical": [x.clone() for x in buffers(c)],
                "steps": c.env.steps.clone(),
                "episode": c.env.episode.clone(),
                "noise": c.generator.get_state(),
                "env_rng": c.env.rng.get_state(),
            }
            c.collect(1, update_norm=False)
            saved["transition"] = {
                key: values[tick].clone() for key, values in c.replay.data.items()
            }
            prefix.append(saved)
        c.collect(229, update_norm=False)
    else:
        for tick, saved in enumerate(prefix[:switch]):
            frame = saved["transition"]
            for sensor in (c.depth, policy.sensor):
                sensor.observe(frame["state"], saved["steps"], saved["episode"], tick)
            c.replay.append(**frame)
        saved = prefix[switch]
        for dest, src in zip(buffers(c), saved["physical"], strict=True):
            dest.copy_(src)
        c.env.steps.copy_(saved["steps"])
        c.env.episode.copy_(saved["episode"])
        c.generator.set_state(saved["noise"])
        c.env.rng.set_state(saved["env_rng"])
        policy.inputs[0] = prefix[0]["inputs_at_reset"]
        policy.first_targets = prefix[0]["first_targets"]
        c.collect(250 - switch, update_norm=False)
    if switch == 250:
        prefix[0].update(
            inputs_at_reset=policy.inputs[0], first_targets=policy.first_targets
        )
    rows = recovery_rows(c, bank)
    endpoints(c, bank, rows, policy.first_targets)
    return rows, initial, policy.inputs, c.env.joints.names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("learner", "control", "bank", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=4201)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    learner, fast, bank = [
        torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        for path in (args.learner, args.control, args.bank)
    ]
    if bank["manifest"].get("event_definition") != "forward_footstep":
        p.error("Requires geometrically verified forward landings")
    k, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(k, scaled_spec(cfg, 0))], pit_floor=learner["config"]["pit_floor"]
    )
    summary = {
        "seed": args.seed,
        "sha256": {
            k: checkpoint_sha256(getattr(args, k))
            for k in ("learner", "control", "bank")
        },
        "arms": {},
    }
    common = {}
    for center in (False, True):
        for fast_first in (False, True):
            prefix = []
            base_inputs = {}
            for switch in (250,) if center else (250, 5, 10, 20):
                tag = (
                    ("FastD" if fast_first else "recovery")
                    + ("_center" if center else "")
                    + ("" if switch == 250 else f"_until_{switch}")
                )
                rows, initial, inputs, names = run(
                    learner,
                    fast,
                    atlas,
                    bank,
                    args.seed,
                    fast_first,
                    switch,
                    prefix,
                    center=center,
                )
                if common.setdefault(center, (initial, inputs[0])) != (
                    initial,
                    inputs[0],
                ):
                    raise ValueError("Unequal reset or first policy inputs")
                if switch == 250:
                    base_inputs = inputs
                elif inputs[switch] != base_inputs[switch]:
                    raise ValueError(f"{tag} handoff input or action mismatch")
                raw = gzip.compress(
                    (json.dumps(rows, allow_nan=False) + "\n").encode(), mtime=0
                )
                (args.output / (tag + ".json.gz")).write_bytes(raw)
                summary["arms"][tag] = {
                    **report(rows),
                    "initial_sha256": initial,
                    "policy_input_sha256": inputs,
                    "rows_sha256": hashlib.sha256(raw).hexdigest(),
                }
                summary["joints"] = names
                print(tag, report(rows), flush=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
