"""Localize errors in predicted action rankings on paired landing recoveries."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from audit_landing_bootstrap import read_raw
from audit_landing_scores import perturbations, source_key
from evaluate_gait_forks import place_recovery
from probe_flat_exploration import setup
from probe_recovery_choices import HORIZON, digest, physical_return, predictions
from summarize_transfer import checkpoint_sha256

from research_a.models.rollout import unpack
from research_a.online.continuous_course import scaled_spec
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.terrain_course import TerrainCourse, stage_specs


def replay_reward(geo, old, after, command, contact, target, previous, force):
    """Directed reward before terminal cost; used only for paired preterminal steps."""
    reward, _ = geo.reward.score(after, command, contact, target, previous, force)
    return reward + 2 * (after[0][:, 0] - old[0][:, 0]).clamp(-0.02, 0.02)


def anchored(c, geo, model, interval, *, swap_inputs=False):
    """Expose actual commands and targets; measure dynamics error at a known horizon."""
    d = c.replay.data
    curves = {}
    for tick in range(HORIZON):
        old = unpack(d["state"][tick])
        if tick % interval == 0:
            state = old
        target, previous, command = (
            d[k][tick] for k in ("target", "previous", "command")
        )
        after, output, force = dynamics_step(
            model, geo, state, target, previous, with_force=True
        )
        contact = output[:, 70:72].sigmoid()
        branches = {f"anchor_{interval}": (state, after, contact, force)}
        if swap_inputs:
            measured = unpack(d["next_state"][tick])
            actual_contact = d["next_contact"][tick].float()
            actual_force = d["foot_force"][tick]
            branches.update(
                real_inputs=(old, measured, actual_contact, actual_force),
                real_motion=(old, measured, contact, force),
                real_contact_and_force=(old, after, actual_contact, actual_force),
            )
        live = (d["episode"][tick] == d["episode"][0]) & ~(
            d["fallen"][tick] | d["timeout"][tick]
        )
        for name, (start, end, feet, loads) in branches.items():
            value = replay_reward(
                geo, start, end, command, feet, target, previous, loads
            )
            curves.setdefault(name, []).append(
                torch.where(live, (0.99**tick) * value, 0.0)
            )
        state = after
    return {k: torch.stack(v).cumsum(0) for k, v in curves.items()}


@torch.no_grad()
def run(cp, actor_cp, natural_weights, bank, atlas, receipt, fast, archived):
    seed = receipt["seed"]
    n = len(bank["states"]["world"])
    torch.manual_seed(4201)
    c, geo, _ = setup(actor_cp, cp, atlas, 4201, n, fast, amplitude=0.08)
    initial = place_recovery(c, bank, 4201)
    noise = perturbations(c.env, seed, False)
    model_trace = []
    score, value, first = predictions(
        cp, c, geo, noise, trace=model_trace, sensor_checkpoint=actor_cp
    )
    if (initial, digest(noise), digest(torch.stack((score, value)))) != (
        receipt["initial"],
        receipt["noise_sha256"],
        receipt["prediction_sha256"],
    ):
        raise ValueError(
            "Mismatch with archived initial states, action noise or model scores"
        )
    natural_trace = []
    predictions(
        dict(cp, model=natural_weights),
        c,
        geo,
        noise,
        trace=natural_trace,
        sensor_checkpoint=actor_cp,
    )
    c.generator.manual_seed(seed + 1)

    def check_noise(eps, steps):
        torch.testing.assert_close(eps * 0.08, noise[c.replay.count], rtol=0, atol=0)
        return eps

    c.collect(HORIZON, update_norm=False, filter_noise=check_noise)
    torch.testing.assert_close(c.replay.data["target"][0], first, rtol=1e-5, atol=1e-6)
    trace = []
    physical_return(c, horizon=HORIZON, trace=trace)
    curves = {
        "free": torch.stack([s for s, _ in model_trace]),
        "natural_free": torch.stack([s for s, _ in natural_trace]),
        "physics": torch.stack([s for s, _ in trace]),
        "alive": torch.stack([a for _, a in trace]),
    }
    model = new_model(c.env.device, cp["config"]).eval()
    model.load_state_dict(cp["model"])
    for interval in (1, 4, 8, 32):
        curves.update(anchored(c, geo, model, interval, swap_inputs=interval == 1))
    model.load_state_dict(natural_weights)
    for interval in (1, 4, 8, 32):
        curves.update(
            {"natural_" + k: v for k, v in anchored(c, geo, model, interval).items()}
        )
    # The manual reward path must reproduce every real, non-terminal prefix.
    valid = curves["alive"]
    torch.testing.assert_close(
        curves["real_inputs"][valid], curves["physics"][valid], atol=4e-5, rtol=2e-5
    )
    curves = {k: v.T.cpu().numpy() for k, v in curves.items()}
    sources = list(
        zip(
            bank["states"]["seed"].tolist(),
            bank["states"]["world"].tolist(),
            strict=True,
        )
    )
    prior = [archived[(*key, seed)] for key in sources]
    curves["archived_physics"] = np.asarray([r["physical_prefix"] for r in prior])
    np.testing.assert_allclose(
        curves["free"][:, -1], [r["model_return"] for r in prior], rtol=0, atol=0
    )
    if fast:
        curves["walk"] = np.array([r["250"]["walk_with_verified_step"] for r in prior])
    curves["keys"] = np.asarray([(*key, seed) for key in sources])
    return curves


def stats(pred, real):
    """All rows retain their paired physical sign, including ties as their own category."""
    return {
        "n": len(real),
        "true_fast_higher": int((real > 0).sum()),
        "pred_fast_higher": int((pred > 0).sum()),
        "agree": int((pred * real > 0).sum()),
        "non_tied": int(((pred != 0) & (real != 0)).sum()),
        "mean_physical_delta": float(real.mean()),
        "mean_predicted_delta": float(pred.mean()),
        "mean_abs_delta_error": float(abs(pred - real).mean()),
    }


def own_choices(arrays):
    """Compare the learner's own four noise realizations within each starting state."""
    keys = arrays["base_keys"]
    pairs = []
    for state in np.unique(keys[:, :2], axis=0):
        ids = np.flatnonzero((keys[:, :2] == state).all(axis=1))
        if len(ids) != 4:
            raise ValueError("Expected four noise seeds per starting state")
        pairs.extend(combinations(ids, 2))
    a, b = np.array(pairs).T
    length = (arrays["base_alive"][a] & arrays["base_alive"][b]).sum(axis=1)
    valid = length > 0
    end = length[valid] - 1

    def difference(name, common):
        values = arrays["base_" + name].astype(float)
        if common:
            return values[a[valid], end] - values[b[valid], end]
        return values[a, -1] - values[b, -1]

    result = {}
    for common, names, actual in (
        (False, ("free", "natural_free"), "archived_physics"),
        (
            True,
            (
                "anchor_1",
                "anchor_4",
                "anchor_8",
                "anchor_32",
                "natural_anchor_1",
                "natural_anchor_4",
                "natural_anchor_8",
                "natural_anchor_32",
                "real_motion",
                "real_contact_and_force",
            ),
            "real_inputs",
        ),
    ):
        real = difference(actual, common)
        for name in names:
            pred = difference(name, common)
            result[name] = {
                "pairs": len(real),
                "agree": int((pred * real > 0).sum()),
                "non_tied": int(((pred != 0) & (real != 0)).sum()),
                "mean_abs_delta_error": float(abs(pred - real).mean()),
                "mean_abs_physical_difference": float(abs(real).mean()),
            }
    return result


def summarize(arrays):
    def delta(name):
        return arrays["fast_" + name].astype(float) - arrays["base_" + name]

    keys = arrays["fast_keys"]
    np.testing.assert_array_equal(keys, arrays["base_keys"])
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Repeated pair keys")
    alive = arrays["base_alive"] & arrays["fast_alive"]
    if np.any(np.diff(alive.astype(int), axis=1) > 0):
        raise ValueError("Reset episodes entered the scoring panel")
    results = {}
    for group, keep in (
        ("all", np.ones(len(keys), dtype=bool)),
        ("archived_walk", arrays["fast_walk"]),
    ):
        # For the retrospective action-replay tests, stop BOTH trajectories at the
        # last jointly live successor. No terminal reward, survival forecast or reset enters.
        length = alive.sum(axis=1)
        valid = keep & (length > 0)
        idx = np.flatnonzero(valid)
        end = length[valid] - 1
        actual = delta("real_inputs")[idx, end]
        out = {
            "states": len(np.unique(keys[keep, :2], axis=0)),
            "closed_loop_by_tick": {},
            "natural_closed_loop_by_tick": {},
            "common_prefix_replay": {
                "pairs_with_no_common_live_step": int((keep & ~valid).sum()),
                "mean_compared_steps": float(length[valid].mean()),
            },
        }
        for t in range(HORIZON):
            out["closed_loop_by_tick"][t + 1] = stats(
                delta("free")[keep, t], delta("archived_physics")[keep, t]
            )
            out["natural_closed_loop_by_tick"][t + 1] = stats(
                delta("natural_free")[keep, t], delta("archived_physics")[keep, t]
            )
        for name in (
            "natural_anchor_1",
            "natural_anchor_4",
            "natural_anchor_8",
            "natural_anchor_32",
            "anchor_1",
            "anchor_4",
            "anchor_8",
            "anchor_32",
            "real_motion",
            "real_contact_and_force",
        ):
            out["common_prefix_replay"][name] = stats(delta(name)[idx, end], actual)
        results[group] = out
    results["within_learner_noise_choices"] = own_choices(arrays)
    results["max_abs_repeat_physical_prefix_error"] = {
        prefix: float(
            np.abs(
                arrays[prefix + "_archived_physics"] - arrays[prefix + "_physics"]
            ).max()
        )
        for prefix in ("base", "fast")
    }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("learner", "fast", "bank", "scores", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--natural",
        type=Path,
        required=True,
        help="Paired natural-start world-model checkpoint",
    )
    args = p.parse_args()
    source = json.loads((args.scores / "summary.json").read_text())
    paths = (args.learner, args.fast, args.bank)
    hashes = [checkpoint_sha256(path) for path in paths]
    if hashes != [
        source["policy_sha256"],
        source["control"]["policy_sha256"],
        source["bank_sha256"],
    ]:
        raise ValueError("Checkpoint or bank checksum mismatch")
    cp, fast, bank = [
        torch.load(path, mmap=True, weights_only=True, map_location="cpu")
        for path in paths
    ]
    natural = torch.load(args.natural, mmap=True, weights_only=True, map_location="cpu")
    if (
        natural["config"] != cp["config"]
        or natural["round"] != cp["round"]
        or natural["run"]["seed"] != cp["run"]["seed"]
        or natural["run"].get("recovery_starts")
    ):
        raise ValueError(
            "Expected the paired natural-start model from the same training round"
        )
    if not cp["config"]["directed_reward"] or cp["config"].get("rising_edge"):
        raise ValueError(
            "This assay requires the directed reward without a rising-edge bonus"
        )
    groups = read_raw(args.scores / "trajectories.json.gz", source["raw_sha256"])
    regular = {source_key(r): r for group in groups for r in group if not r["broad"]}
    walks = {
        source_key(r): r
        for r in read_raw(
            args.scores / "walking_control.json.gz", source["control"]["raw_sha256"]
        )
    }
    if set(regular) != set(walks):
        raise ValueError("Mismatched source-state or noise-seed panel")
    args.output.mkdir(parents=True, exist_ok=False)
    key, cfg = next(iter(stage_specs("D", "validation", [1])))
    atlas = TerrainCourse(
        [(key, scaled_spec(cfg, 0))], pit_floor=cp["config"]["pit_floor"]
    )
    arrays = {}
    for is_fast, name, policy, archived, receipts in (
        (False, "base", cp, regular, [r for r in source["receipts"] if not r["broad"]]),
        (True, "fast", fast, walks, source["control"]["receipts"]),
    ):
        batches = []
        for receipt in sorted(receipts, key=lambda r: r["seed"]):
            batches.append(
                run(
                    cp,
                    policy,
                    natural["model"],
                    bank,
                    atlas,
                    receipt,
                    is_fast,
                    archived,
                )
            )
            print(name, receipt["seed"], flush=True)
        arrays.update(
            {f"{name}_{k}": np.concatenate([b[k] for b in batches]) for k in batches[0]}
        )
    for name in ("base", "fast"):
        if set(map(tuple, arrays[name + "_keys"])) != set(regular):
            raise ValueError("Some archived pairs are missing from replay")
    raw = args.output / "prefixes.npz"
    np.savez_compressed(raw, **arrays)
    out = {
        "checkpoints_and_bank_sha256": hashes,
        "natural_checkpoint_sha256": checkpoint_sha256(args.natural),
        "prefixes_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "original_physics_sha256": [
            source["raw_sha256"],
            source["control"]["raw_sha256"],
        ],
        **summarize(arrays),
    }
    (args.output / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
