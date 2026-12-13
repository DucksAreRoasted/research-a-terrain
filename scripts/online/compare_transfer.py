"""Paired development evidence. Resample geometries within terrain families."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    data = json.loads(path.read_text())
    rows = {(r["kind"], r["tile"], r["seed"], r["repeat"]): r for r in data["rows"]}
    if not rows or len(rows) != len(data["rows"]):
        raise ValueError("Empty or duplicate paired observations")
    return rows, dict(source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      checkpoint=data["sha256"])


def compare(reference, candidate):
    a, left = read(reference)
    b, right = read(candidate)
    if a.keys() != b.keys():
        raise ValueError("Unpaired observations")
    groups = defaultdict(lambda: defaultdict(list))
    pairs = []
    for key in sorted(a):
        x, y = a[key], b[key]
        groups[key[0]][key[1]].append(y["passed"]-x["passed"])
        pairs.append([*key, int(x["passed"]), int(y["passed"])])
    rng = np.random.default_rng(917)
    draws, counts = [], {}
    for kind, tiles in groups.items():
        means = np.array([np.mean(v) for v in tiles.values()])
        draws.append(rng.choice(means, (10000, len(means))).mean(1))
        counts[kind] = [sum(int(r["passed"]) for k, r in arm.items() if k[0] == kind)
                        for arm in (a, b)]
    interval = np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist()
    def diagnostics(rows):
        def total(k):
            return sum(r.get(k, 0) for r in rows.values())
        return dict(passed=int(total("passed")), episodes=len(rows),
                    supported=int(total("supported_landings")), loaded=int(total("loaded_landings")),
                    approach_action_mae=total("approach_action_delta")/max(1,total("approach_steps")))
    return dict(reference=left, candidate=right, counts=counts, baseline=diagnostics(a),
                intervention=diagnostics(b), paired_macro_delta_ci95=interval,
                pair_columns=["kind","tile","seed","repeat","reference","candidate"], pairs=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(compare(args.reference, args.candidate), ensure_ascii=False,
                                      allow_nan=False)+"\n")
