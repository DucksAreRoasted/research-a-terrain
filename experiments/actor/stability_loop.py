"""Score each replica once on the locked split. Never use test performance for selection."""

import json
from concurrent.futures import ProcessPoolExecutor

import torch

from experiments.actor.closed_loop import trial
from experiments.actor.stability import OUT, SEEDS, SHA
from research_a.models.fixed_actor import POLICY
from scripts.collect_world_model import ROOT, digest


def run(job):
    seed, mode, tid, sha = job
    folder = OUT / str(seed)
    path = folder / "runs" / f"{mode}_{tid}.json"
    trace = path.with_suffix(".npz")
    if path.exists() and trace.exists():
        row = json.loads(path.read_text())
        assert row["sha"] == sha and digest(trace) == row["trace"]
        return row
    # The proprio path uses the same checkpoint with a constant zero map.
    row = trial((tid, "proprio" if mode == "masked" else mode, folder))
    if mode == "masked":
        (folder / "runs" / f"proprio_{tid}.npz").replace(trace)
    row.update(mode=mode, seed=seed, sha=sha, trace=digest(trace))
    path.write_text(json.dumps(row, allow_nan=False))
    return row


def main():
    import sys

    torch.set_num_threads(1)
    plan = json.loads((OUT / "protocol.json").read_text())
    assert tuple(plan["seeds"]) == SEEDS and digest(POLICY) == plan["policy"]
    assert digest(ROOT / "action_ranking/frozen_h8.pt") == plan["world"]
    seed = int(sys.argv[1])
    assert seed in SEEDS
    folder = OUT / str(seed)
    log = json.loads((folder / "training.json").read_text())
    ref = json.loads((OUT / "108/training.json").read_text())
    for key in (
        "policy",
        "world",
        "steps",
        "train",
        "validation",
        "task_reward",
        "baseline",
    ):
        assert log[key] == ref[key]
    sha = digest(folder / "best.pt")
    assert sha == log["sha256"] and log["seed"] == seed and ref["sha256"] == SHA
    (folder / "runs").mkdir(exist_ok=True)
    modes = ["actor", "masked"] + (["base"] if seed == 108 else [])
    jobs = [(seed, m, tid, sha) for tid in plan["tiles"] for m in modes]
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(run, jobs))
    assert digest(folder / "best.pt") == sha
    (folder / "closed_loop.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
