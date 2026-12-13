"""Paired, development-only physical interventions on a fixed EMA policy.

The dynamic-camera rollout also evaluates alternative sensory inputs at its
own pre-action states. Only the dynamic-camera action advances that rollout.
"""

import argparse
import hashlib
import json
from math import dist
from pathlib import Path
from statistics import mean

import torch
from evaluate_pstm_holdout import evaluate, holdout_sensor
from summarize_transfer import checkpoint_sha256

from research_a.online.course_depth import DEPTH_AGE, EXPOSURE_STEPS

MODES = ("dynamic", "flat", "stopped", "nominal", "truth")


class PerceptionAudit:
    def __init__(self, mode, stop_tick):
        self.mode = mode
        self.stop_tick = stop_tick
        last_exposure = (stop_tick - 1) // EXPOSURE_STEPS * EXPOSURE_STEPS
        self.expired = last_exposure + DEPTH_AGE + 1
        self.sums = {}
        self.sensors = {}
        self.landings = []

    def start(self, checkpoint, env, geometry):
        state = torch.cat((env.state(), env.ctrl), dim=1)
        self.initial = hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
        if self.mode == "dynamic":
            for mode in ("nominal", "stopped", "truth"):
                self.sensors[mode] = holdout_sensor(
                    checkpoint,
                    env,
                    geometry,
                    truth=mode == "truth",
                    nominal=mode == "nominal",
                )

    def add(self, name, values, mask):
        if name not in self.sums:
            self.sums[name] = torch.zeros_like(mask, dtype=torch.float64)
        self.sums[name] += torch.where(mask, values, 0)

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
        x = raw[:, 0] - env.origins[:, 0]
        phases = {"all": live, "approach": live & (x >= 1.0) & (x < 1.55)}
        if tick < self.stop_tick:
            phases["before_stop"] = live
        if tick >= self.expired:
            phases["expired"] = live
        cells = scan.view(len(x), 2, -1)[:, :, 2:51]
        coverage = (cells != 2).float().mean((1, 2))
        for phase, selected in phases.items():
            self.add(f"{phase}/ticks", torch.ones_like(x), selected)
            self.add(f"{phase}/coverage_sum", coverage, selected)
        if self.mode != "dynamic":
            return
        normal_target = env.joints.targets(action)
        scans = {"flat": flattened}
        for mode, sensor in self.sensors.items():
            expose = (
                torch.full_like(live, tick < self.stop_tick)
                if mode == "stopped"
                else None
            )
            scans[mode] = sensor.observe(
                raw, env.steps, env.episode, tick, expose=expose
            )
        for mode, alternative in scans.items():
            cmd = actor.transform(
                actor.mean(history, mask, command, alternative)
            ).clamp(-10, 10)
            delta = (env.joints.targets(cmd) - normal_target).abs().mean(1)
            for phase, selected in phases.items():
                self.add(f"{phase}/{mode}_target_mae_sum", delta, selected)

    def after_step(self, tick, feet, bearing):
        # Store only the first frame of each newly load-bearing foot in the obstacle area.
        envs, sides = bearing.nonzero(as_tuple=True)
        if len(envs):
            samples = torch.cat(
                (envs[:, None], sides[:, None], feet[envs, sides]), dim=1
            )
            self.landings.extend(
                (int(e), tick + 1, int(s), xyz) for e, s, *xyz in samples.tolist()
            )

    def attach(self, rows):
        sums = {k: v.tolist() for k, v in self.sums.items()}
        for i, row in enumerate(rows):
            row["perception"] = {k: v[i] for k, v in sums.items()}
            row["obstacle_load_onsets"] = []
        for env, step, foot, xyz in self.landings:
            rows[env]["obstacle_load_onsets"].append(
                {"step": step, "foot": foot, "tile_xyz_m": xyz}
            )
        assert sum(r["loaded_landings"] for r in rows) == len(self.landings)


def run(cp, args, mode):
    rows, initial = [], {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        audit = PerceptionAudit(mode, args.stop_tick)
        outcomes = evaluate(
            cp,
            args.rows,
            args.repeats,
            seed,
            args.steps,
            stage="D",
            flatten_heights=mode == "flat",
            nominal=mode == "nominal",
            truth=mode == "truth",
            stop_tick=args.stop_tick if mode == "stopped" else None,
            audit=audit,
        )
        audit.attach(outcomes)
        initial[seed] = audit.initial
        rows.extend(outcomes)
    return {"mode": mode, "initial_state_controls_sha256": initial, "rows": rows}


def phase_totals(rows, phase, mode):
    stats = [row["perception"] for row in rows]
    ticks = sum(record.get(f"{phase}/ticks", 0) for record in stats)

    def per_tick(field):
        return (
            sum(record.get(f"{phase}/{field}", 0) for record in stats) / ticks
            if ticks
            else None
        )

    result = {"ticks": int(ticks), "visible_fraction": per_tick("coverage_sum")}
    if mode == "dynamic":
        result["alternative_joint_target_mae_rad"] = {
            other: per_tick(f"{other}_target_mae_sum") for other in MODES[1:]
        }
    return result


def first_landing(row, foot):
    return next(
        (event for event in row["obstacle_load_onsets"] if event["foot"] == foot), None
    )


def summarize(arms):
    normal = arms["dynamic"]
    summary = {}

    def key(row):
        return row["tile"], row["repeat"], row["seed"]

    reference = {key(r): r for r in normal["rows"]}
    for mode, arm in arms.items():
        rows = arm["rows"]
        if (
            arm["initial_state_controls_sha256"]
            != normal["initial_state_controls_sha256"]
            or len({key(r) for r in rows}) != len(rows)
            or set(map(key, rows)) != reference.keys()
        ):
            raise ValueError(f"Unmatched observations: {mode}")
        phases = {
            phase: phase_totals(rows, phase, mode)
            for phase in ("all", "approach", "before_stop", "expired")
        }
        common = []
        for r in rows:
            for foot in range(2):
                a, b = first_landing(reference[key(r)], foot), first_landing(r, foot)
                if a and b:
                    common.append(dist(a["tile_xyz_m"][:2], b["tile_xyz_m"][:2]))
        summary[mode] = {
            "episodes": len(rows),
            "passed": int(sum(r["passed"] for r in rows)),
            "fell": int(sum(r["fell"] for r in rows)),
            "exited": int(sum(r["exited"] for r in rows)),
            "mean_farthest_tile_x_m": mean(r["farthest_m"] for r in rows),
            "paired_pass_gains": sum(
                r["passed"] > reference[key(r)]["passed"] for r in rows
            ),
            "paired_pass_losses": sum(
                r["passed"] < reference[key(r)]["passed"] for r in rows
            ),
            "loaded_landings": int(sum(r["loaded_landings"] for r in rows)),
            "common_episode_feet_with_obstacle_landing": len(common),
            "mean_first_paired_landing_xy_difference_m": mean(common)
            if common
            else None,
            "by_family": {
                kind: [
                    int(sum(r["passed"] for r in rows if r["kind"] == kind)),
                    sum(r["kind"] == kind for r in rows),
                ]
                for kind in sorted({r["kind"] for r in rows})
            },
            "phases": phases,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1209, 1210])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1050)
    parser.add_argument("--stop-tick", type=int, default=25)
    args = parser.parse_args()
    if not 0 < args.stop_tick < args.steps:
        parser.error("Stop tick must be after the initial exposure and before the end")
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if cp["fpm"] is None or cp["fpm_round"] <= cp["run"]["fpm_bootstrap"]:
        parser.error(
            "The dynamic baseline requires a checkpoint with an active online FPM"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
        "round": cp["round"],
        "rows": args.rows,
        "seeds": args.seeds,
        "repeats": args.repeats,
        "steps": args.steps,
        "stop_tick": args.stop_tick,
        "first_fully_expired_tick": PerceptionAudit("stopped", args.stop_tick).expired,
    }
    arms = {}
    for mode in MODES:
        arms[mode] = run(cp, args, mode)
        (args.output / f"{mode}.json").write_text(
            json.dumps({**metadata, **arms[mode]}, allow_nan=False) + "\n"
        )
        print(mode, sum(r["passed"] for r in arms[mode]["rows"]), flush=True)
    (args.output / "summary.json").write_text(
        json.dumps({**metadata, "arms": summarize(arms)}, indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
