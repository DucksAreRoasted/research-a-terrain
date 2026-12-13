"""Aggregate natural holdouts. Bootstrap paired tiles and seeds, never individual timesteps."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(paths):
    rows = {}
    fingerprints = []
    for path in paths:
        doc = json.loads(path.read_text())
        fingerprints.append(doc["sha256"])
        for row in doc["rows"]:
            key = (doc["train_seed"], row["seed"], row["tile"], row["repeat"])
            if key in rows:
                raise ValueError(f"Duplicate evaluation row {key}")
            rows[key] = row
    return rows, fingerprints


def summarize(rows):
    def total(k):
        return sum(x[k] for x in rows)

    def ratio(k, n):
        return total(k) / total(n) if total(n) else None

    keys = [
        "passed",
        "fell",
        "exited",
        "return",
        "farthest_m",
        "steps",
        "horizontal_impacts",
    ]
    keys.extend(k for k in rows[0] if k.startswith(("reward_", "fall_")))
    edge = {}
    if "edge_landings" in rows[0]:
        edge["edge_landing_rate"] = ratio("edge_landings", "landings")
    return dict(
        n=len(rows),
        **edge,
        **{k: total(k) / len(rows) for k in keys},
        low_support_rate=ratio("low_support", "landings"),
        landings=total("landings"),
        loaded_knee_rad=ratio("knee_sum", "loaded"),
        blind_fraction=ratio("blind_steps", "steps"),
        reward_per_blind_step=ratio("blind_return", "blind_steps"),
    )


def compare(left, right, keys):
    metrics = ["passed", "fell", "exited", "return", "farthest_m", "steps", "horizontal_impacts"]
    metrics.extend(k for k in left[keys[0]] if k.startswith(("reward_", "fall_")))
    ratios = {
        "low_support_rate": ("low_support", "landings"),
        "loaded_knee_rad": ("knee_sum", "loaded"),
        "blind_fraction": ("blind_steps", "steps"),
    }
    if "edge_landings" in left[keys[0]]:
        ratios["edge_landing_rate"] = ("edge_landings", "landings")
    levels = [sorted({k[i] for k in keys}) for i in range(4)]
    shape = tuple(map(len, levels))
    if np.prod(shape) != len(keys):
        raise ValueError(
            "Paired bootstrap expects a complete seed × tile × repeat design"
        )
    fields = metrics + [field for pair in ratios.values() for field in pair]
    # Average repeats within a cell. Resample the same cells in both arms.
    values = np.array([
        [[arm[k][m] for m in fields] for arm in (left, right)]
        for k in sorted(keys)
    ]).reshape(*shape, 2, len(fields)).mean(axis=3)
    rng = np.random.default_rng(108)
    draws = [values.mean(axis=(0, 1, 2))]
    for _ in range(2000):
        indices = [rng.integers(0, n, n) for n in shape[:3]]
        draws.append(values[np.ix_(*indices)].mean(axis=(0, 1, 2)))
    means = np.stack(draws)
    estimates = {m: means[:, :, j] for j, m in enumerate(metrics)}
    for name, (numerator, denominator) in ratios.items():
        num = means[:, :, fields.index(numerator)]
        den = means[:, :, fields.index(denominator)]
        estimates[name] = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    result = {}
    for name, estimate in estimates.items():
        delta = estimate[:, 1] - estimate[:, 0]
        draws = delta[1:][np.isfinite(delta[1:])]
        result[name] = dict(
            delta=float(delta[0]) if np.isfinite(delta[0]) else None,
            ci95=np.percentile(draws, [2.5, 97.5]).tolist() if len(draws) else None,
            valid_draws=len(draws),
        )
    return result


def read_probes(paths):
    probes = {}
    for path in paths:
        natural = json.loads(path.read_text())
        name = path.name.removesuffix("-natural.json") + "-terrain.json"
        probe = json.loads(path.with_name(name).read_text())
        if probe["sha256"] != natural["sha256"]:
            raise ValueError(f"Probe checkpoint mismatch for {path}")
        for terrain, row in probe["pstm"].items():
            key = (terrain, natural["train_seed"], probe["seed"], probe["course"]["scene_sha256"])
            if key in probes:
                raise ValueError(f"Duplicate obstacle probe {key}")
            probes[key] = row
    return probes


def compare_probes(left, right):
    """Resample matched training runs and approach indices within each obstacle."""
    if left.keys() != right.keys():
        raise ValueError("Mismatched obstacle probes")
    result = {}
    for terrain in sorted({key[0] for key in left}):
        keys = sorted(key for key in left if key[0] == terrain)
        rng = np.random.default_rng(108)
        runs = rng.integers(len(keys), size=(2000, len(keys), 1))
        n = left[keys[0]]["n"]
        approaches = rng.integers(n, size=(2000, len(keys), n))
        result[terrain] = {}
        for field in ("pre_clearance_delta_rows", "first_support_rows", "beyond_support_rows", "pass_rows"):
            paired = []
            for key in keys:
                a = np.asarray(left[key][field], dtype=float)
                b = np.asarray(right[key][field], dtype=float)
                if a.shape != (n,) or b.shape != (n,):
                    raise ValueError(f"Unpaired approaches for {key}")
                if "support" in field:
                    # No touchdown counts as no supported touchdown per attempt.
                    a, b = (a >= 0.75).astype(float), (b >= 0.75).astype(float)
                paired.append(b - a)
            delta = np.stack(paired)
            samples = delta[runs, approaches]
            counts = np.isfinite(samples).sum(axis=(1, 2))
            valid = counts > 0
            draws = np.nansum(samples, axis=(1, 2))[valid] / counts[valid]
            by_seed = {}
            for seed in sorted({key[1] for key in keys}):
                rows = delta[[key[1] == seed for key in keys]]
                by_seed[str(seed)] = float(np.nanmean(rows)) if np.isfinite(rows).any() else None
            result[terrain][field] = dict(
                pairs=int(np.isfinite(delta).sum()),
                delta=float(np.nanmean(delta)) if np.isfinite(delta).any() else None,
                ci95=np.percentile(draws, [2.5, 97.5]).tolist() if len(draws) else None,
                valid_draws=len(draws),
                by_train_seed=by_seed,
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline", nargs="+", required=True, type=Path)
    p.add_argument("--candidate", nargs="+", required=True, type=Path)
    p.add_argument("--by-tile-and-seed", action="store_true")
    p.add_argument("--probes", action="store_true", help="Pair sibling *-terrain.json obstacle trials")
    args = p.parse_args()
    left, a = read(args.baseline)
    right, b = read(args.candidate)
    if left.keys() != right.keys():
        raise ValueError("Mismatched evaluation sets")
    result = dict(
        baseline=a,
        candidate=b,
        train_seeds=sorted({k[0] for k in left}),
        eval_seeds=sorted({k[1] for k in left}),
        bootstrap_seed=108,
        note="Candidate minus baseline. Single training seed intervals are conditional on that seed.",
    )
    groups = {"all": list(left)}
    for key, row in left.items():
        if row["kind"] != right[key]["kind"]:
            raise ValueError(f"Mismatched terrain for {key}")
        groups.setdefault(row["kind"], []).append(key)
        if args.by_tile_and_seed:
            groups.setdefault("tile/" + key[2], []).append(key)
            groups.setdefault(f"train/{key[0]}", []).append(key)
            groups.setdefault(f"eval/{key[1]}", []).append(key)
    for group, keys in groups.items():
        result[group] = dict(
            baseline=summarize([left[k] for k in keys]),
            candidate=summarize([right[k] for k in keys]),
            paired=compare(left, right, keys),
        )
    if args.probes:
        result["probes"] = compare_probes(read_probes(args.baseline), read_probes(args.candidate))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
