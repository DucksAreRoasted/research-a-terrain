"""Summarize complete evaluation batches and verify numbered checkpoint cadence."""

import argparse
import hashlib
import json
from pathlib import Path


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(path):
    cfg = json.loads((path / "config.json").read_text())
    metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    last = metrics[-1]["round"]
    first = cfg.get("first_round", 1)
    if [m["round"] for m in metrics] != list(range(first, last+1)):
        raise ValueError("Incomplete training history")
    evaluations = []
    for f in sorted(path.glob("eval_*.json"), key=lambda f: int(f.stem.split("_")[1])):
        data = json.loads(f.read_text())
        rows = data["outcomes"]
        by_kind = {}
        for kind in sorted({r["kind"] for r in rows}):
            group = [r for r in rows if r["kind"] == kind]
            by_kind[kind] = dict(passed=sum(r["passed"] for r in group), total=len(group),
                                 fell=sum(r["fell"] for r in group),
                                 mean_x=sum(r["farthest_m"] for r in group)/len(group))
        evaluations.append(dict(round=int(f.stem.split("_")[1]), by_kind=by_kind, **data["progress"]))
    expected = [] if cfg.get("offline_eval") else sorted(
        {i for i in range(first, last+1) if i % cfg["eval_every"] == 0} | {last}
    )
    if [e["round"] for e in evaluations] != expected:
        raise ValueError("Incomplete evaluations")
    snapshots = {}
    saves = {i for i in range(first, last+1) if i % cfg["save_every"] == 0} | {last}
    improvements = [e["round"] for e in evaluations if e["new_best"]]
    saves.update(improvements)
    tiered = cfg.get("tiered_checkpoints", False)
    if tiered:
        from research_a.online.transfer import full_milestone
        legacy = "checkpoint_policy" not in cfg
        saves.update(i for i in range(first, last+1) if full_milestone(i, legacy=legacy))
    for i in sorted(saves):
        if tiered and i != last and not full_milestone(i, legacy=legacy):
            snapshots[i] = checkpoint_sha256(path / f"weights_{i}.pt")
        else:
            snapshots[i] = checkpoint_sha256(path / f"models_{i}.pt")
            if tiered and not (path / f"weights_{i}.pt").is_file():
                raise ValueError(f"Missing weights at round {i}")
    best = improvements[-1] if improvements else None
    aliases = [("latest", last), ("best", best)]
    if tiered and not legacy and len(saves) > 1:
        aliases.append(("previous", sorted(saves)[-2]))
    for alias, index in aliases:
        if index is None:
            continue
        if tiered and index != last and not full_milestone(index, legacy=legacy):
            import torch
            cp = torch.load(path / f"{alias}.pt", weights_only=True, mmap=True, map_location="cpu")
            if cp["round"] != index or not cp.get("restart"):
                raise ValueError(f"Incorrect {alias} alias")
            continue
        if checkpoint_sha256(path / f"{alias}.pt") != snapshots[index]:
            raise ValueError(f"Incorrect {alias} alias")
    return dict(config=cfg, last=last, best=best, transitions=metrics[-1]["transitions"],
                actor_updates=metrics[-1]["actor_updates"], evaluations=evaluations, snapshots=snapshots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.run), indent=2, allow_nan=False)+"\n")
