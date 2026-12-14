"""Test the landing Critic against a physical continuation by the policy it evaluates."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
from audit_landing_scores import perturbations, source_key
from evaluate_gait_forks import place_recovery
from probe_flat_exploration import setup
from probe_landing_handoff import PolicyPair
from probe_recovery_choices import digest, physical_return, predictions
from summarize_transfer import checkpoint_sha256

from research_a.models.rollout import unpack
from research_a.online.continuous_course import scaled_spec
from research_a.online.terrain_course import TerrainCourse, stage_specs


def read_raw(path, sha):
    data = gzip.decompress(path.read_bytes())
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Archived panel checksum mismatch")
    return json.loads(data)


def paired(fast, base):
    pairs = [(r, base[source_key(r)]) for r in fast]
    out = {
        "n": len(pairs),
        "distinct_states": len({source_key(a)[:2] for a, b in pairs}),
    }
    realized = [a["common_return"] - b["common_return"] for a, b in pairs]
    for metric in (
        "common_return",
        "wm_bootstrap",
        "real_prefix_critic",
        "fast_or_base_continuation",
        "real_prefix",
        "model_prefix",
        "critic_on_real_tail",
        "real_tail_contribution",
    ):
        delta = [a[metric] - b[metric] for a, b in pairs]
        out[metric] = {
            "higher": sum(x > 0 for x in delta),
            "mean_difference": mean(delta),
            "agree_with_measured_sign": sum(
                (x > 0) == (y > 0)
                for x, y in zip(delta, realized, strict=True)
                if x != 0 and y != 0
            ),
            "non_tied": sum(
                x != 0 and y != 0 for x, y in zip(delta, realized, strict=True)
            ),
        }
    live = [
        (a, b)
        for a, b in pairs
        if a["alive_at_switch"]
        and b["alive_at_switch"]
        and a["ticks_to_switch"] == b["ticks_to_switch"]
    ]
    out["both_live_same_switch"] = {
        "n": len(live),
        "states": len({source_key(a)[:2] for a, _ in live}),
    }
    for metric in ("real_state_value", "model_state_value"):
        differences = [a[metric] - b[metric] for a, b in live]
        realized_tail = [
            a["observed_tail_from_switch"] - b["observed_tail_from_switch"]
            for a, b in live
        ]
        by_state = {}
        for (a, _), x, y in zip(live, differences, realized_tail, strict=True):
            by_state.setdefault(source_key(a)[:2], []).append((x, y))
        out["both_live_same_switch"][metric] = {
            "correct_tail_sign": sum(
                x * y > 0 for x, y in zip(differences, realized_tail, strict=True)
            ),
            "non_tied": sum(
                x * y != 0 for x, y in zip(differences, realized_tail, strict=True)
            ),
            "correct_state_mean_sign": sum(
                sum(x for x, y in rs) * sum(y for x, y in rs) > 0
                for rs in by_state.values()
            ),
            "non_tied_states": sum(
                sum(x for x, y in rs) * sum(y for x, y in rs) != 0
                for rs in by_state.values()
            ),
        }
    out["mean_paired_error"] = {
        metric: mean(a[metric] - b[metric] for a, b in pairs)
        for metric in (
            "prefix_error",
            "state_and_survival_error",
            "value_error_on_real_state",
        )
    }
    out["max_abs_prefix_reward_difference_vs_archived"] = max(
        abs(r["archived_prefix_difference"]) for pair in pairs for r in pair
    )
    out["score_variants"] = {}
    for label in fast[0]["score_variants"]:
        matched = [
            (a, b)
            for a, b in pairs
            if all(
                r["ticks_to_switch"] == r["score_variants"][label]["switch"]
                for r in (a, b)
            )
        ]
        differences = [
            a["score_variants"][label]["score"] - b["score_variants"][label]["score"]
            for a, b in matched
        ]
        physical = [a["common_return"] - b["common_return"] for a, b in matched]
        out["score_variants"][label] = {
            "matched_cut": len(matched),
            "higher": sum(x > 0 for x in differences),
            "correct_sign": sum(
                x * y > 0 for x, y in zip(physical, differences, strict=True)
            ),
            "non_tied": sum(
                x * y != 0 for x, y in zip(physical, differences, strict=True)
            ),
        }
    return out


@torch.no_grad()
def run_arm(cp, fast, atlas, bank, seed, fast_prefix, archived, reference):
    n = len(bank["states"]["world"])
    torch.manual_seed(4201)
    policy_cp = fast if fast_prefix else cp
    c, geo, _ = setup(policy_cp, cp, atlas, 4201, n, fast_prefix, amplitude=0.08)
    initial = place_recovery(c, bank, 4201)
    noise = perturbations(c.env, seed, False)
    boot = {}
    score, full, first = predictions(
        cp, c, geo, noise, sensor_checkpoint=policy_cp, bootstrap_details=boot
    )
    if (
        initial != reference["initial"]
        or digest(noise) != reference["noise_sha256"]
        or digest(torch.stack((score, full))) != reference["prediction_sha256"]
    ):
        raise ValueError(
            "Prospective scores, reset or noise differ from archived panel"
        )
    cut = boot["ticks"]
    variants = {}
    for label, fixed, bf16 in (
        ("fixed_fp32", True, False),
        ("dynamic_bf16", False, True),
        ("fixed_bf16", True, True),
    ):
        details = {}
        _, alternative, _ = predictions(
            cp,
            c,
            geo,
            noise,
            sensor_checkpoint=policy_cp,
            bootstrap_details=details,
            fixed_command=fixed,
            bf16=bf16,
        )
        variants[label] = (details["ticks"].tolist(), alternative.tolist())
    del c
    # Both arms use the learner and its live camera whenever the estimated tail starts.
    torch.manual_seed(4201)
    c, geo, _ = setup(cp, cp, atlas, 4201, n, False, amplitude=0.08)
    if place_recovery(c, bank, 4201) != initial:
        raise ValueError("Physical fork reset differs from the scored reset")
    if fast_prefix:
        c.actor = PolicyPair(c, geo, fast, True, cut)
    c.generator.manual_seed(seed + 1)
    c.collect(250, update_norm=False)
    d = c.replay.data
    torch.testing.assert_close(d["target"][0], first, atol=1e-6, rtol=1e-5)
    actual = []
    measured = physical_return(c, horizon=250, trace=actual)
    total = torch.stack([s for s, _ in actual])
    alive = torch.stack([a for _, a in actual])
    world = torch.arange(n, device=c.env.device)
    cutoff_state = unpack(d["next_state"][cut - 1, world])
    contact = d["next_contact"][cut - 1, world].float()
    value = boot["critic"](
        c.env.feedback_reward.critic_features(
            cutoff_state, contact, geo.command(cutoff_state)
        )
    ).squeeze(-1)
    live = alive[cut - 1, world]
    discount = 0.99 ** cut.float()
    real_prefix = total[cut - 1, world]
    empirical_tail = (measured - real_prefix) / discount
    weighted_value = discount * live * value
    hybrid = real_prefix + weighted_value
    # Isolate errors on the same continuation target, in discounted reward units.
    prefix_error = boot["prefix"] - real_prefix
    state_and_survival = boot["weight"] * boot["value"] - weighted_value
    remaining_value_error = weighted_value - discount * empirical_tail
    torch.testing.assert_close(
        prefix_error + state_and_survival + remaining_value_error,
        full - measured,
        atol=4e-5,
        rtol=2e-5,
    )
    first_episode = d["episode"] == d["episode"][:1]
    duration = first_episode.sum(0)
    rows = []
    for i in range(n):
        key = (int(bank["states"]["seed"][i]), int(bank["states"]["world"][i]), seed)
        prior = archived[key]
        t = int(cut[i])
        row = {
            "source_seed": key[0],
            "source_world": key[1],
            "seed": seed,
            "fast_prefix": fast_prefix,
            "archived_walk": prior["250"]["walk_with_verified_step"]
            if fast_prefix
            else prior["walked_5s"],
            "fast_or_base_continuation": prior["return_5s"],
            "ticks_to_switch": t,
            "predicted_event": bool(boot["event"][i]),
            "common_return": float(measured[i]),
            "time_s": int(duration[i]) * 0.02,
            "right_censored": bool(alive[-1, i]),
            "alive_at_switch": bool(live[i]),
            "model_prefix": float(boot["prefix"][i]),
            "real_prefix": float(real_prefix[i]),
            "archived_prefix_difference": float(real_prefix[i])
            - prior["physical_prefix"][t - 1],
            "model_weight": float(boot["weight"][i]),
            "model_state_value": float(boot["value"][i]),
            "real_state_value": float(value[i]) if live[i] else None,
            "observed_tail_from_switch": float(empirical_tail[i]) if live[i] else None,
            "critic_on_real_tail": float(weighted_value[i]),
            "real_tail_contribution": float(discount[i] * empirical_tail[i]),
            "wm_bootstrap": float(full[i]),
            "real_prefix_critic": float(hybrid[i]),
            "prefix_error": float(prefix_error[i]),
            "state_and_survival_error": float(state_and_survival[i]),
            "value_error_on_real_state": float(remaining_value_error[i]),
        }
        row["score_variants"] = {
            label: {"switch": times[i], "score": scores[i]}
            for label, (times, scores) in variants.items()
        }
        rows.append(row)
    if fast_prefix:
        c.actor = c.actor.base
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("learner", "fast", "bank", "scores", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((args.scores / "summary.json").read_text())
    paths = (args.learner, args.fast, args.bank)
    hashes = [checkpoint_sha256(path) for path in paths]
    if hashes != [
        summary["policy_sha256"],
        summary["control"]["policy_sha256"],
        summary["bank_sha256"],
    ]:
        raise ValueError("Different model or bank")
    cp, fast, bank = [
        torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        for path in paths
    ]
    candidates = read_raw(args.scores / "trajectories.json.gz", summary["raw_sha256"])
    regular = {source_key(r): r for rows in candidates for r in rows if not r["broad"]}
    controls = {
        source_key(r): r
        for r in read_raw(
            args.scores / "walking_control.json.gz", summary["control"]["raw_sha256"]
        )
    }
    if set(regular) != set(controls):
        raise ValueError("Unmatched panel")
    key, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    records = []
    for fast_prefix in (False, True):
        receipts = (
            summary["control"]["receipts"]
            if fast_prefix
            else [r for r in summary["receipts"] if not r["broad"]]
        )
        for ref in receipts:
            rows = run_arm(
                cp,
                fast,
                atlas,
                bank,
                ref["seed"],
                fast_prefix,
                controls if fast_prefix else regular,
                ref,
            )
            records.extend(rows)
            print(
                ref["seed"],
                fast_prefix,
                "events",
                sum(r["predicted_event"] for r in rows),
                "alive at switch",
                sum(r["alive_at_switch"] for r in rows),
                flush=True,
            )
    raw = (json.dumps(records, allow_nan=False) + "\n").encode()
    (args.output / "rows.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    fast_rows = [r for r in records if r["fast_prefix"]]
    learner = {source_key(r): r for r in records if not r["fast_prefix"]}
    if any(r["right_censored"] for r in records):
        raise ValueError(
            "Some learner continuations are truncated; extend the physical follow-up"
        )
    out = {
        "learner_sha256": hashes[0],
        "control_sha256": hashes[1],
        "bank_sha256": hashes[2],
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "total_arms": len(records),
        "right_censored": 0,
        "all": paired(fast_rows, learner),
        "archived_continuous_fast_walks": paired(
            [r for r in fast_rows if r["archived_walk"]], learner
        ),
        "bootstrap_tick_counts": {
            label: dict(sorted(Counter(r["ticks_to_switch"] for r in arm).items()))
            for label, arm in (("B", learner.values()), ("FastD", fast_rows))
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(out, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
