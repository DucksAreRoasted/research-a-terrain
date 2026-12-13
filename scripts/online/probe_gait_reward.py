"""Measure the B reward of two policies' real actions from paired development resets.

Replay each policy's measured joint targets in the B dynamics model from the
same initial physical state. The 32-step return omits critic bootstrapping.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from evaluate_pstm_holdout import evaluate
from summarize_transfer import checkpoint_sha256
from train_terrain_wm import BFloatMLP, Imagination

from research_a.models.rollout import unpack
from research_a.online.course_reward import touchdown_event
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.low_step import StepActor
from research_a.online.policy import flat_returns

HORIZONS = (1, 8, 16, 32)


class GaitRewardAudit:
    def __init__(self, reference, model, anchor_interval, use_critic):
        self.use_critic = use_critic
        self.anchor_interval = anchor_interval
        self.reference = reference
        self.model = model
        self.totals = {"physical": {}, "imagined": {}}
        self.snapshots = {}

    def start(self, cp, env, geometry):
        self.env = env
        self.geo = geometry
        self.geo.configure_world(self.reference["config"], env.atlas)
        self.geo.reward = env.feedback_reward
        state = torch.cat((env.state(), env.ctrl), dim=1)
        self.initial = hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
        self.weights = {mode: state.new_ones(env.num_envs) for mode in self.totals}
        if self.use_critic:
            actor = StepActor(self.reference["config"]).to(env.device)
            args = SimpleNamespace(
                **{**self.reference["run"], "actor_backend": "eager"}
            )
            critic = Imagination(actor, self.model, self.geo, env.joints, args).critic
            if args.amp == "bf16":
                critic = BFloatMLP(*critic)
            self.critic = critic.eval()
            self.critic.load_state_dict(self.reference["critic"])
            self.paths = {
                mode: {
                    "rewards": [],
                    "survival": [],
                    "values": [state.new_zeros(len(state))],
                    "events": [],
                    "contact": state.new_zeros(len(state), 2),
                }
                for mode in self.totals
            }

    def before_step(
        self,
        tick,
        env,
        actor,
        history,
        mask,
        command,
        scan,
        flattened,
        action,
        raw,
        live,
    ):
        if tick >= HORIZONS[-1]:
            return
        self.physical = unpack(raw)
        if tick == 0:
            self.command = command
        if tick % self.anchor_interval == 0:
            self.prediction = self.physical
        self.previous = env.joints.from_controls(env.ctrl)
        self.target = env.joints.targets(action)
        self.live = live.clone()

    def add_reward(self, mode, old, new, contact, forces, falling):
        terms = {}
        score, missing = self.geo.reward.score(
            new, self.command, contact, self.target, self.previous, forces, terms=terms
        )
        progress = 2 * (new[0][:, 0] - old[0][:, 0]).clamp(-0.02, 0.02)
        terms["directed_progress"] = progress
        terms["fall_cost"] = -falling
        reward = score + progress - falling
        torch.testing.assert_close(sum(terms.values()), reward, atol=3e-5, rtol=2e-5)
        terms["total"] = reward
        if self.use_critic:
            path = self.paths[mode]
            path["rewards"].append(reward)
            path["survival"].append(1 - falling)
            path["events"].append(touchdown_event(path["contact"], contact, missing))
            path["contact"] = contact
            features = self.geo.reward.critic_features(new, contact, self.command)
            path["values"].append(self.critic(features).squeeze(-1))

        for name, value in terms.items():
            weighted = self.weights[mode] * value
            self.totals[mode][name] = self.totals[mode].get(name, 0) + weighted
        self.weights[mode] *= 0.99 * (1 - falling)

    def after_step(self, tick, feet, bearing):
        if tick >= HORIZONS[-1]:
            return
        env = self.env
        measured = unpack(env.state())
        after, output, forces = dynamics_step(
            self.model,
            self.geo,
            self.prediction,
            self.target,
            self.previous,
            with_force=True,
        )
        self.add_reward(
            "imagined",
            self.prediction,
            after,
            output[:, 70:72].sigmoid(),
            forces,
            self.geo.reward.termination(after, soft=True),
        )
        self.prediction = after
        self.weights["physical"] *= self.live
        torch.testing.assert_close(
            self.target[self.live], env.joints.from_controls(env.ctrl)[self.live]
        )
        self.add_reward(
            "physical",
            self.physical,
            measured,
            (env.foot_forces[:, -1].norm(dim=-1) > 1).float(),
            env.foot_forces.mean(1),
            env.fallen.float(),
        )
        step = tick + 1
        if step in HORIZONS:
            self.snapshots[step] = {
                mode: {k: v.tolist() for k, v in values.items()}
                for mode, values in self.totals.items()
            }
            if self.use_critic:
                for mode, path in self.paths.items():
                    value, _ = flat_returns(
                        path["rewards"],
                        path["survival"],
                        path["values"],
                        path["events"],
                    )
                    self.snapshots[step][mode]["critic_return"] = value.tolist()
                    self.snapshots[step][mode]["touchdown_cut"] = (
                        torch.stack(path["events"]).any(0).tolist()
                    )


def compare(rollouts):
    a, b = (rollouts[key] for key in ("B", "FastD"))
    if set(a) != set(b):
        raise ValueError("Unpaired development rollouts")
    result = {}
    for horizon in HORIZONS:
        changes = {"physical": [], "imagined": []}
        terms = {}
        for key in sorted(a):
            left, right = a[key], b[key]
            if left["initial_batch"] != right["initial_batch"]:
                raise ValueError("Initial conditions differ")
            for mode, differences in changes.items():
                old, new = (r["horizons"][horizon][mode] for r in (left, right))
                differences.append(new["total"] - old["total"])
                for name, old_value in old.items():
                    terms.setdefault(mode, {}).setdefault(name, []).append(
                        new[name] - old_value
                    )
        result[horizon] = {
            "mean_FastD_minus_B": {
                mode: {k: mean(v) for k, v in values.items()}
                for mode, values in terms.items()
            },
            "count_FastD_higher": {
                mode: sum(x > 0 for x in diff) for mode, diff in changes.items()
            },
            "strict_order_disagreements": sum(
                x * y < 0
                for x, y in zip(changes["physical"], changes["imagined"], strict=True)
            ),
            "pairs": len(a),
        }
        if "critic_return" in left["horizons"][horizon]["physical"]:
            result[horizon]["critic_return_FastD_higher"] = {
                mode: sum(
                    b[k]["horizons"][horizon][mode]["critic_return"]
                    > a[k]["horizons"][horizon][mode]["critic_return"]
                    for k in a
                )
                for mode in changes
            }
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="B training checkpoint and reward")
    p.add_argument("comparison", type=Path, help="Walking policy checkpoint")
    p.add_argument("output", type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    p.add_argument("--seeds", nargs="+", type=int, default=[1209, 1210])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument(
        "--world-weights",
        type=Path,
        help="Offline world-model state dict for scoring the same EMA actions",
    )
    p.add_argument(
        "--anchor-interval",
        type=int,
        choices=[1, 4, 8, 16, 32],
        default=32,
        help="Diagnostic only: restart the model at the measured pose every N steps; 32 is fully open-loop",
    )
    p.add_argument(
        "--training-return",
        action="store_true",
        help="Also measure the checkpoint critic and touchdown bootstrap with training network precision",
    )
    args = p.parse_args()
    if args.steps < HORIZONS[-1]:
        p.error("Evaluation must include a complete first 32 steps")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoints = {
        name: torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        for name, path in (("B", args.reference), ("FastD", args.comparison))
    }
    ref = checkpoints["B"]
    if not ref["config"]["directed_reward"] or ref["config"].get("rising_edge"):
        p.error(
            "This diagnostic uses the directed B objective without a rising-edge bonus"
        )
    config = ref["config"]
    model = new_model(torch.device("cuda"), config).eval()
    weights = (
        ref["model"]
        if args.world_weights is None
        else torch.load(args.world_weights, weights_only=True, map_location="cpu")
    )
    if args.training_return and ref["run"]["amp"] == "bf16":
        model.net = BFloatMLP(*model.net)
    model.load_state_dict(weights)
    rollouts = {}
    for name, cp in checkpoints.items():
        # Use the B collision and scoring implementation for both policies.
        cp = dict(
            cp,
            config=dict(
                cp["config"],
                **{
                    k: config[k]
                    for k in (
                        "course_collision",
                        "edge_reward",
                        "edge_radius",
                        "edge_weight",
                        "pit_floor",
                    )
                },
            ),
        )
        data = {}
        for seed in args.seeds:
            torch.manual_seed(seed)
            audit = GaitRewardAudit(
                ref, model, args.anchor_interval, args.training_return
            )
            rows = evaluate(
                cp, args.rows, args.repeats, seed, args.steps, stage="D", audit=audit
            )
            for i, r in enumerate(rows):
                if r["steps"] < HORIZONS[-1]:
                    raise ValueError("Action sequence terminated before 32 steps")
                key = (r["tile"], r["seed"], r["repeat"])
                if key in data:
                    raise ValueError("Duplicate episode")
                data[key] = {
                    "tile": key[0],
                    "seed": key[1],
                    "repeat": key[2],
                    "initial_batch": audit.initial,
                    "steps": r["steps"],
                    "fell": r["fell"],
                    "farthest_m": r["farthest_m"],
                    "horizons": {
                        h: {
                            m: {k: v[i] for k, v in terms.items()}
                            for m, terms in snapshot.items()
                        }
                        for h, snapshot in audit.snapshots.items()
                    },
                }
        rollouts[name] = data
        (args.output / f"{name}.json").write_text(
            json.dumps(list(data.values()), allow_nan=False) + "\n"
        )
    summary = {
        "weights": {
            k: checkpoint_sha256(v)
            for k, v in (("B", args.reference), ("FastD", args.comparison))
        },
        "seeds": args.seeds,
        "rows": args.rows,
        "repeats": args.repeats,
        "observed_steps": args.steps,
        "world_weights_sha256": checkpoint_sha256(args.world_weights)
        if args.world_weights
        else None,
        "anchor_interval": args.anchor_interval,
        "reward_only": not args.training_return,
        "discount": 0.99,
        "physical_outcomes": {
            name: {
                "mean_farthest_x_m": mean(r["farthest_m"] for r in rows.values()),
                "falls": sum(r["fell"] for r in rows.values()),
                "episodes": len(rows),
            }
            for name, rows in rollouts.items()
        },
        "horizons": compare(rollouts),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(summary["horizons"][32], flush=True)


if __name__ == "__main__":
    main()
