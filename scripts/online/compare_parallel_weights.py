"""Check whether scheduling changes the saved training state or any logged losses."""

import argparse
import json
from pathlib import Path

import torch


def compare(left, right):
    paths = [left, right]
    configs = [json.loads((p/"config.json").read_text()) for p in paths]
    allowed = {"output", "async_after", "profile_phases", "checkpoint"}
    if any(configs[0].get(k) != configs[1].get(k) for k in set.union(*map(set, configs))-allowed):
        raise ValueError("Use identical inputs and settings apart from scheduling or timing")
    logs = [list(map(json.loads, (p/"metrics.jsonl").read_text().splitlines())) for p in paths]
    if any(len(rows) != configs[0]["rounds"] for rows in logs):
        raise ValueError("Incomplete history")
    fields = ("round", "transitions", "falls_or_exits", "actor_loss", "critic_loss", "wm_loss", "fpm_loss")
    different = [x["round"] for x,y in zip(*logs, strict=True)
                 if any(x.get(k) != y.get(k) for k in fields)]
    filename = f"models_{configs[0]['rounds']}.pt"
    checkpoints = [torch.load(p/filename, map_location="cpu", weights_only=True) for p in paths]
    if any(c["round"] != configs[0]["rounds"] for c in checkpoints):
        raise ValueError("Stale weights")
    report = dict(rounds=len(logs[0]), first_different_metrics_round=next(iter(different), None),
                  differing_rounds=len(different), tensors={})
    for name in ("actor", "ema", "model", "critic", "fpm", "course_sampler"):
        a,b = (c[name] for c in checkpoints)
        if a.keys() != b.keys():
            raise ValueError("State schema mismatch")
        tensors = [k for k in a if torch.is_tensor(a[k])]
        delta = [float((a[k].double()-b[k].double()).abs().max()) for k in tensors]
        report["tensors"][name] = dict(count=len(tensors), unequal=sum(v != 0 for v in delta),
                                        max_abs=max(delta, default=0.))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2, allow_nan=False))
