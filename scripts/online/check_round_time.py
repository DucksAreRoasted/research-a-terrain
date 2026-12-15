"""Check steady-state full training time from consecutive synchronized round logs."""

import argparse
import itertools
import json
import statistics
from pathlib import Path


def measure(rows, window=100, budget=0.8):
    pairs = []
    for a, b in itertools.pairwise(rows):
        if (
            b["round"] == a["round"] + 1
            and a.get("overlapping")
            and b.get("overlapping")
            and a.get("fpm_active")
            and b.get("fpm_active")
            and b["actor_updates"] == a["actor_updates"] + 1
        ):
            pairs.append((b["time_s"] - a["time_s"], b))
        else:
            pairs.clear()
    if len(pairs) < window:
        raise ValueError(
            f"Only {len(pairs)} consecutive full rounds with FPM and async collection"
        )
    sample = pairs[-window:]
    seconds = [t for t, _ in sample]
    avg = statistics.mean(seconds)
    return {
        "start": sample[0][1]["round"],
        "end": sample[-1][1]["round"],
        "mean_s": avg,
        "median_s": statistics.median(seconds),
        "p95_s": statistics.quantiles(seconds, n=100, method="inclusive")[94],
        "within_budget": sum(t <= budget for t in seconds) / window,
        "budget_s": budget,
        "pass_mean": avg <= budget,
        "phases_s": {
            k: statistics.mean(row[k] for _, row in sample)
            for k in (
                "collect_s",
                "wm_s",
                "fpm_and_logging_s",
                "actor_critic_s",
                "publish_s",
                "simulation_s",
            )
            if all(k in row for _, row in sample)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--window", type=int, default=100)
    args = parser.parse_args()
    if args.window < 2:
        parser.error("Need at least two rounds")
    report = measure(
        [json.loads(line) for line in args.metrics.read_text().splitlines()],
        args.window,
    )
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["pass_mean"] else 1)
