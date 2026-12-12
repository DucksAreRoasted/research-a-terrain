"""Compare matched round snapshots and per-round scalar training traces."""

import argparse
import json
from pathlib import Path
import torch


def compare(a, b):
    errors = []
    mismatches = []

    def walk(x, y, path):
        if type(x) is not type(y):
            mismatches.append(path)
        elif isinstance(x, dict):
            if x.keys() != y.keys():
                mismatches.append(path)
            for k in x.keys() & y.keys():
                walk(x[k], y[k], f"{path}/{k}")
        elif isinstance(x, (tuple, list)):
            if len(x) != len(y):
                mismatches.append(path)
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}/{i}")
        elif isinstance(x, torch.Tensor):
            if x.shape != y.shape or x.dtype != y.dtype:
                mismatches.append(path)
            elif not torch.equal(x, y):
                if x.is_floating_point():
                    errors.append(float((x - y).abs().max()))
                else:
                    mismatches.append(path)
        elif x != y:
            mismatches.append(path)

    walk(a, b, "")
    return dict(
        max_abs=max(errors, default=0.0),
        changed_float_tensors=len(errors),
        other_differences=mismatches,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("resumed", type=Path)
    args = p.parse_args()
    paths = (args.original, args.resumed)
    a, b = [
        torch.load(x, weights_only=True, map_location="cpu", mmap=True) for x in paths
    ]
    if a["round"] != b["round"]:
        p.error("Match the final rounds")
    keys = "actor ema critic model fpm wm_optimizers actor_optimizers critic_optimizer fpm_optimizer continuous_state".split()
    result = {k: compare(a[k], b[k]) for k in keys}
    for k in a["restart"]:
        result[k] = compare(a["restart"][k], b["restart"][k])
    for k in ("qpos", "qvel", "episode", "steps", "tile"):
        result[k] = compare(a["restart"]["env"][k], b["restart"]["env"][k])

    result["round"] = a["round"]
    for key in ("actor", "ema"):
        result[key + "_network"] = compare(
            *[
                {
                    name: t
                    for name, t in cp[key].items()
                    if not name.startswith(("norm.", "extra_norm."))
                }
                for cp in (a, b)
            ]
        )
    r, s = (cp["restart"]["replay"] for cp in (a, b))
    first = {}
    if (r["count"], r["capacity"]) == (s["count"], s["capacity"]):
        for key, x in r["data"].items():
            y = s["data"][key]
            for t in range(max(0, r["count"] - r["capacity"]), r["count"]):
                slot = t % r["capacity"]
                if not torch.equal(x[slot], y[slot]):
                    first[key] = t
                    break
    result["first_different_replay_tick"] = first

    def trace(x):
        rows = map(json.loads, (x.parent / "metrics.jsonl").read_text().splitlines())
        return {r["round"]: r for r in rows if r["round"] <= a["round"]}

    left, right = map(trace, paths)
    result["round_deltas"] = {
        i: {
            k: abs(left[i][k] - r[k])
            for k in ("wm_loss", "actor_loss", "critic_loss", "transitions", "fpm_loss")
            if k in r and k in left[i]
        }
        for i, r in right.items()
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
