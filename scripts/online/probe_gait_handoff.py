"""Estimate physical returns when B takes over after a walking or standing prefix."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
import warp as wp
from evaluate_pstm_holdout import evaluate, holdout_sensor
from summarize_transfer import checkpoint_sha256
from train_terrain_wm import BFloatMLP, Imagination

from research_a.models.rollout import unpack
from research_a.online.low_step import StepActor


class Handoff:
    def __init__(self, reference, switch, takeover, prefix):
        self.prefix_states = prefix
        self.replay_prefix = prefix is not None and len(prefix) > 0
        self.reference = reference
        self.switch = switch
        self.takeover = takeover

    def start(self, cp, env, geo):
        cfg = self.reference["config"]
        self.actor = StepActor(cfg).to(env.device).eval()
        self.actor.load_state_dict(self.reference["ema"])
        self.sensor = holdout_sensor(self.reference, env, geo)
        args = SimpleNamespace(**{**self.reference["run"], "actor_backend": "eager"})
        critic = Imagination(self.actor, None, geo, env.joints, args).critic
        if args.amp == "bf16":
            critic = BFloatMLP(*critic)
        self.critic = critic.eval()
        self.critic.load_state_dict(self.reference["critic"])
        self.env = env
        self.initial = hashlib.sha256(
            torch.cat((env.state(), env.ctrl), 1).cpu().numpy().tobytes()
        ).hexdigest()
        self.prefix = env.qpos.new_zeros(env.num_envs)
        self.tail = torch.zeros_like(self.prefix)
        self.displacement = torch.zeros_like(self.prefix)
        self.return_after_fall = torch.zeros_like(self.prefix, dtype=torch.bool)
        self.survived_ticks = torch.zeros_like(env.steps)
        self.action_difference = torch.zeros_like(self.prefix)

    def control(self, t, env, geo, history, mask, cmd, raw, action):
        # Replay all pre-handoff exposures into B's sensor before its first action.
        b_scan = self.sensor.observe(raw, env.steps, env.episode, t)
        b_action = self.actor.transform(
            self.actor.mean(history, mask, cmd, b_scan)
        ).clamp(-10, 10)
        if t == self.switch:
            self.switch_state = raw.clone()
            self.continuation_inputs = hashlib.sha256(
                torch.cat(
                    (
                        history.flatten(1),
                        mask.float(),
                        b_scan,
                        cmd,
                        action,
                        b_action,
                        env.ctrl,
                    ),
                    1,
                )
                .cpu()
                .numpy()
                .tobytes()
            ).hexdigest()
            self.switch_x = raw[:, 0].clone()
            self.b_critic = self.critic(
                env.feedback_reward.critic_features(
                    unpack(raw), (env.foot_forces[:, -1].norm(dim=-1) > 1).float(), cmd
                )
            ).squeeze(-1)
            self.action_difference = (
                (env.joints.targets(action) - env.joints.targets(b_action))
                .abs()
                .mean(1)
            )
        return b_action if self.takeover and t >= self.switch else action

    def before_step(
        self, t, env, actor, history, mask, command, scan, flattened, action, raw, live
    ):
        self.old_x = raw[:, 0]
        self.previous = env.joints.from_controls(env.ctrl)
        self.cmd = command
        self.live = live.clone()
        if t == self.switch and not live.all():
            raise ValueError("An episode ended before the fixed handoff")

    def after_step(self, t, feet, bearing):
        env = self.env
        if self.prefix_states is not None and t < self.switch:
            # Rebuild both camera and proprioception histories from the exact same
            # sequence. Preserve the physical contact solver state for the fork.
            buffers = (
                env.qpos,
                env.qvel,
                env.ctrl,
                env.foot_forces,
                wp.to_torch(env.sim.wp_data.qacc_warmstart),
            )
            if self.replay_prefix:
                for dest, value in zip(buffers, self.prefix_states[t], strict=True):
                    dest.copy_(value)
            else:
                self.prefix_states.append(tuple(value.clone() for value in buffers))
        raw = env.state()
        reward, _ = env.feedback_reward.score(
            unpack(raw),
            self.cmd,
            (env.foot_forces[:, -1].norm(dim=-1) > 1).float(),
            env.joints.from_controls(env.ctrl),
            self.previous,
            env.foot_forces.mean(1),
        )
        reward = (
            reward
            + 2 * (raw[:, 0] - self.old_x).clamp(-0.02, 0.02)
            - env.fallen.float()
        )
        reward = reward.masked_fill(~self.live, 0)
        if t < self.switch:
            self.prefix += 0.99**t * reward
        else:
            self.tail += 0.99 ** (t - self.switch) * reward
            self.survived_ticks += self.live.long()
            self.return_after_fall |= self.live & env.fallen
            self.displacement = torch.where(
                self.live, raw[:, 0] - self.switch_x, self.displacement
            )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("walking_policy", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--switch", type=int, default=32)
    p.add_argument("--tail", type=int, default=500)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    p.add_argument("--seeds", type=int, nargs="+", default=[1209, 1210])
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args()
    if min(a.switch, a.tail, a.repeats) < 1:
        p.error("Positive durations and repeats required")
    a.output.mkdir(parents=True, exist_ok=False)
    ref, fast = (
        torch.load(x, mmap=True, weights_only=True, map_location="cpu")
        for x in (a.reference, a.walking_policy)
    )
    if not ref["config"].get("directed_reward") or ref["config"].get("rising_edge"):
        p.error("Expected B directed reward")
    shared = {
        k: ref["config"][k]
        for k in (
            "course_collision",
            "edge_reward",
            "edge_radius",
            "edge_weight",
            "pit_floor",
        )
    }
    fast = {**fast, "config": {**fast["config"], **shared}}
    metadata = {
        "switch": a.switch,
        "tail": a.tail,
        "discount": 0.99,
        "rows": a.rows,
        "seeds": a.seeds,
        "repeats": a.repeats,
        "checkpoint_sha256": {
            "B": checkpoint_sha256(a.reference),
            "FastD": checkpoint_sha256(a.walking_policy),
        },
    }
    arms = {}
    prefixes = {seed: [] for seed in a.seeds}
    for name, cp, takeover in (
        ("B_to_B", ref, True),
        ("FastD_to_B", fast, True),
        ("FastD_to_FastD", fast, False),
    ):
        records = []
        for seed in a.seeds:
            torch.manual_seed(seed)
            audit = Handoff(
                ref, a.switch, takeover, None if name == "B_to_B" else prefixes[seed]
            )
            outcomes = evaluate(
                cp,
                a.rows,
                a.repeats,
                seed,
                a.switch + a.tail,
                stage="D",
                audit=audit,
                action_override=audit.control,
            )
            metrics = {
                "prefix_return": audit.prefix,
                "measured_tail_return": audit.tail,
                "B_value_at_switch": audit.b_critic,
                "tail_ticks": audit.survived_ticks,
                "tail_fell": audit.return_after_fall,
                "tail_displacement_m": audit.displacement,
                "handoff_joint_target_mae_rad": audit.action_difference,
            }
            metrics = {k: v.tolist() for k, v in metrics.items()}
            for i, row in enumerate(outcomes):
                switch_pose = audit.switch_state[i].cpu().tolist()
                records.append(
                    {
                        "tile": row["tile"],
                        "seed": seed,
                        "repeat": row["repeat"],
                        "initial": audit.initial,
                        "switch_state": switch_pose,
                        "continuation_input_sha256": audit.continuation_inputs,
                        **{k: values[i] for k, values in metrics.items()},
                    }
                )
        arms[name] = records
        (a.output / f"{name}.json").write_text(
            json.dumps(records, allow_nan=False) + "\n"
        )
        print(name, mean(r["measured_tail_return"] for r in records), flush=True)
    for rows in zip(*arms.values(), strict=True):
        if len({(r["tile"], r["seed"], r["repeat"], r["initial"]) for r in rows}) != 1:
            raise ValueError("Unpaired resets")
    b, fb, ff = arms.values()
    same_prefix = max(
        abs(x - y)
        for a1, a2 in zip(fb, ff, strict=True)
        for x, y in zip(a1["switch_state"], a2["switch_state"], strict=True)
    )
    metadata["max_walking_prefix_state_difference"] = same_prefix
    if any(
        x["continuation_input_sha256"] != y["continuation_input_sha256"]
        for x, y in zip(fb, ff, strict=True)
    ):
        raise ValueError(
            "Policy histories, scans, commands, or actions at the walking fork differ"
        )
    if same_prefix != 0:
        raise ValueError(f"Walking prefixes diverge by {same_prefix}")
    summary = {
        name: {
            k: mean(r[k] for r in rows)
            for k in (
                "prefix_return",
                "measured_tail_return",
                "B_value_at_switch",
                "tail_ticks",
                "tail_fell",
                "tail_displacement_m",
                "handoff_joint_target_mae_rad",
            )
        }
        for name, rows in arms.items()
    }
    metadata["episodes_per_arm"] = len(b)
    metadata["more_tail_return_walking_prefix_with_B"] = sum(
        y["measured_tail_return"] > x["measured_tail_return"]
        for x, y in zip(b, fb, strict=True)
    )
    metadata["higher_B_value_walking_prefix"] = sum(
        y["B_value_at_switch"] > x["B_value_at_switch"]
        for x, y in zip(b, fb, strict=True)
    )
    (a.output / "summary.json").write_text(
        json.dumps({**metadata, "arms": summary}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
