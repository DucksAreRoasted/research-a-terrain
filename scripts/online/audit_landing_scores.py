"""Score a fixed landing action library prospectively, then measure its physical return."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch
from evaluate_gait_forks import place_recovery, recovery_rows
from probe_flat_exploration import setup
from probe_landing_continuity import LandingActions
from probe_recovery_choices import (
    HORIZON,
    concordance,
    digest,
    physical_return,
    predictions,
)
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import scaled_spec
from research_a.online.terrain_course import TerrainCourse, stage_specs


def perturbations(env, seed, broad):
    rng = torch.Generator(device=env.device).manual_seed(seed + 1)
    samples = []
    previous = None
    for _ in range(HORIZON):
        x = torch.randn(env.ctrl.shape, device=env.device, generator=rng)
        if broad:
            previous = (
                x if previous is None else 0.90 * previous + math.sqrt(1 - 0.90**2) * x
            )
            x = (1.6 / 0.08) * previous
        samples.append(0.08 * x)
    return torch.stack(samples)


def ranking(groups):
    outcome = {}
    for name, subset in (
        ("all", lambda r: True),
        ("regular", lambda r: not r["broad"]),
        ("broad", lambda r: r["broad"]),
    ):
        groups_here = [[r for r in rows if subset(r)] for rows in groups]
        result = {"states": len(groups_here), "choices_per_state": len(groups_here[0])}
        for predictor in ("model_return", "model_bootstrap", "physical_return"):
            selected = [max(rows, key=lambda r: r[predictor]) for rows in groups_here]
            step_rank = []
            for rows in groups_here:
                for r in rows:
                    if r["opposite_tick"] is not None:
                        step_rank.append(
                            1 + sum(other[predictor] > r[predictor] for other in rows)
                        )
            result[predictor] = {
                "selected_mean_physical_return": mean(
                    r["physical_return"] for r in selected
                ),
                "within_state_concordance": concordance(
                    groups_here, predictor, "physical_return"
                ),
                "selected_steps": sum(r["opposite_tick"] is not None for r in selected),
                "selected_alive_2s": sum(r["alive_2s"] for r in selected),
                "stepping_candidate_ranks": step_rank,
            }
        result["uniform_mean_physical_return"] = mean(
            mean(r["physical_return"] for r in group) for group in groups_here
        )
        result["uniform_expected_steps"] = sum(
            mean(r["opposite_tick"] is not None for r in group) for group in groups_here
        )
        outcome[name] = result
    return outcome


def source_key(row):
    return row["source_seed"], row["source_world"], row["seed"]


def compare_pairs(candidates, regular):
    result = {
        "pairs": len(candidates),
        "distinct_states": len({source_key(r)[:2] for r in candidates}),
    }
    if not candidates:
        return result
    differences = {
        name: []
        for name in (
            "model_return",
            "model_bootstrap",
            "return_5s",
            "physical_return",
            "physical_common_prefix",
        )
    }
    components = {h: {} for h in ("32", "250")}
    for r in candidates:
        base = regular[source_key(r)]
        duration = r.get("duration_s", r.get("time_s"))
        common = min(HORIZON, round(50 * duration), round(50 * base["time_s"]))
        for name in ("model_return", "model_bootstrap", "return_5s"):
            differences[name].append(r[name] - base[name])
        for name, tick in (
            ("physical_return", HORIZON),
            ("physical_common_prefix", common),
        ):
            differences[name].append(
                r["physical_prefix"][tick - 1] - base["physical_prefix"][tick - 1]
            )
        for h, terms in components.items():
            for key, value in r["components"][h].items():
                terms.setdefault(key, []).append(value - base["components"][h][key])
    for name, values in differences.items():
        sources = {}
        for r, v in zip(candidates, values, strict=True):
            sources.setdefault(source_key(r)[:2], []).append(v)
        source_means = [mean(xs) for xs in sources.values()]
        result[name] = {
            "higher": sum(v > 0 for v in values),
            "mean_delta": mean(values),
            "sources_with_higher_mean": sum(v > 0 for v in source_means),
            "equal_source_mean_delta": mean(source_means),
        }
    for h, terms in components.items():
        result[f"reward_components_{h}"] = {k: mean(v) for k, v in terms.items()}
    return result


def compare_policies(groups, controls):
    regular = {source_key(r): r for group in groups for r in group if not r["broad"]}
    broad = [r for group in groups for r in group if r["broad"]]
    if len(regular) != len(controls) or set(regular) != {
        source_key(r) for r in controls
    }:
        raise ValueError("Mismatched physical control roster")
    return {
        "broad_all": compare_pairs(broad, regular),
        "broad_second_steps": compare_pairs(
            [r for r in broad if r["opposite_tick"] is not None], regular
        ),
        "walking_control_all": compare_pairs(controls, regular),
        "walking_control_5s": compare_pairs(
            [r for r in controls if r["250"]["walk_with_verified_step"]], regular
        ),
    }


def collect_candidate(c, seed, broad, noise):
    policy = LandingActions(c, 0, broad)
    c.actor = policy
    c.generator.manual_seed(seed + 1)

    def audited_noise(eps, steps):
        t = c.replay.count
        eps = policy.noise(eps, steps)
        if t < HORIZON:
            torch.testing.assert_close(0.08 * eps, noise[t], rtol=0, atol=0)
        return eps

    c.collect(250, update_norm=False, filter_noise=audited_noise)
    c.actor = policy.base


def measure(c, bank):
    trace = []
    parts = {HORIZON: None, 250: None}
    physical_return(c, horizon=250, trace=trace, term_trace=parts)
    rows = recovery_rows(c, bank)
    totals = torch.stack([tr[0] for tr in trace[:HORIZON]]).T.cpu().tolist()
    for i, row in enumerate(rows):
        row["components"] = {
            str(h): {k: float(v[i]) for k, v in term.items()}
            for h, term in parts.items()
        }
        row["physical_prefix"] = totals[i]
        row["return_5s"] = float(trace[-1][0][i])
    return trace, rows


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "bank", "original", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--walking-control", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)

    def load(path):
        return torch.load(path, weights_only=True, mmap=True, map_location="cpu")

    cp, bank = load(args.policy), load(args.bank)
    old = json.loads((args.original / "summary.json").read_text())
    cp_hash, bank_hash = checkpoint_sha256(args.policy), checkpoint_sha256(args.bank)
    if (cp_hash, bank_hash) != (old["policy_sha256"], old["bank_sha256"]):
        raise ValueError("Different policy or bank from physical benchmark")
    key, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    n = len(bank["states"]["world"])
    groups = [[] for _ in range(n)]
    receipts = []
    for broad in (False, True):
        path = args.original / f"ramp_0_explore_{int(broad)}.json.gz"
        by_seed = {}
        for r in json.loads(gzip.decompress(path.read_bytes())):
            by_seed.setdefault(r["noise_seed"], []).append(r)
        for seed in old["seeds"]:
            torch.manual_seed(4201)
            c, geo, _ = setup(cp, cp, atlas, 4201, n, False, amplitude=0.08)
            initial = place_recovery(c, bank, 4201)
            if initial != old["initial_sha256"][str(seed)]:
                raise ValueError("Physical transplant differs from evaluation")
            noise = perturbations(c.env, seed, broad)
            model = []
            score, bootstrap, first = predictions(cp, c, geo, noise, trace=model)
            receipt = {
                "seed": seed,
                "broad": broad,
                "initial": initial,
                "noise_sha256": digest(noise),
                "prediction_sha256": digest(torch.stack((score, bootstrap))),
            }
            collect_candidate(c, seed, broad, noise)
            d = c.replay.data
            torch.testing.assert_close(d["target"][0], first, rtol=1e-5, atol=1e-6)
            actual, rows = measure(c, bank)
            truth = actual[HORIZON - 1][0]
            changed = 0
            for i, (r, prior) in enumerate(zip(rows, by_seed[seed], strict=True)):
                if any(
                    r[k] != prior[k]
                    for k in ("source_seed", "source_world", "foot", "onset_step")
                ):
                    raise ValueError("Mispaired source")
                changed += int(
                    r["verified_opposite_tick"] != prior["verified_opposite_tick"]
                )
                groups[i].append(
                    {
                        "state": i,
                        "source_seed": r["source_seed"],
                        "source_world": r["source_world"],
                        "time_s": r["duration_s"],
                        "seed": seed,
                        "broad": broad,
                        "opposite_tick": r["verified_opposite_tick"],
                        "alive_2s": r["100"]["survived"],
                        "model_return": float(score[i]),
                        "model_bootstrap": float(bootstrap[i]),
                        "physical_return": float(truth[i]),
                        "return_5s": r["return_5s"],
                        "walked_5s": r["250"]["walk_with_verified_step"],
                        "components": r["components"],
                        "physical_prefix": r["physical_prefix"],
                        "horizons": {
                            h: {
                                "model_return": float(model[h - 1][0][i]),
                                "physical_return": float(actual[h - 1][0][i]),
                                "model_survival": float(model[h - 1][1][i]),
                                "physical_survival": bool(actual[h - 1][1][i]),
                            }
                            for h in (1, 8, 16, 32)
                        },
                    }
                )
            receipts.append({**receipt, "changed_opposite_tick_vs_archived": changed})
            print(seed, broad, changed, flush=True)
            del c
    raw = (json.dumps(groups, allow_nan=False) + "\n").encode()
    (args.output / "trajectories.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    summary = {
        "policy_sha256": cp_hash,
        "bank_sha256": bank_hash,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "receipts": receipts,
        "ranking": ranking(groups),
    }
    if args.walking_control:
        fast = load(args.walking_control)
        controls = []
        controls_receipts = []
        for seed in old["seeds"]:
            torch.manual_seed(4201)
            c, geo, _ = setup(fast, cp, atlas, 4201, n, True, amplitude=0.08)
            initial = place_recovery(c, bank, 4201)
            if initial != old["initial_sha256"][str(seed)]:
                raise ValueError("Walking-control states differ")
            if not c.actor.directed_reward or c.actor.rising_edge:
                raise ValueError(
                    "Walking-policy scoring must use the same directed reward"
                )
            noise = perturbations(c.env, seed, False)
            model_trace = []
            score, bootstrap, first = predictions(
                cp, c, geo, noise, trace=model_trace, sensor_checkpoint=fast
            )
            controls_receipts.append(
                {
                    "seed": seed,
                    "initial": initial,
                    "noise_sha256": digest(noise),
                    "prediction_sha256": digest(torch.stack((score, bootstrap))),
                }
            )
            collect_candidate(c, seed, False, noise)
            torch.testing.assert_close(
                c.replay.data["target"][0], first, rtol=1e-5, atol=1e-6
            )
            _, rows = measure(c, bank)
            for i, row in enumerate(rows):
                row.update(
                    seed=seed,
                    model_return=float(score[i]),
                    model_bootstrap=float(bootstrap[i]),
                    model_survival_32=float(model_trace[-1][1][i]),
                )
            controls.extend(rows)
            print("FastD", seed, flush=True)
        raw = (json.dumps(controls, allow_nan=False) + "\n").encode()
        (args.output / "walking_control.json.gz").write_bytes(
            gzip.compress(raw, mtime=0)
        )
        summary["paired_physical_and_model"] = compare_policies(groups, controls)
        summary["control"] = {
            "policy_sha256": checkpoint_sha256(args.walking_control),
            "receipts": controls_receipts,
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
        }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
