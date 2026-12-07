"""Paired h8 closed-loop evaluation with a shared unchanged controller reference."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch

from experiments.actor.closed_loop import trial
from experiments.actor.report import summarize
from research_a.models.fixed_actor import POLICY
from scripts.collect_world_model import ROOT, digest


def compare(rows, old):
    return summarize(
        [v for v in rows if v["mode"] != "base"]
        + [dict(v, mode="base") for v in old if v["mode"] == "actor"]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode", choices=["uniform", "edge", "compare", "selective", "compare-selective"]
    )
    mode = p.parse_args().mode
    torch.set_num_threads(1)
    old = json.loads((ROOT / "actor_reward_v2/closed_loop.json").read_text())
    if mode.startswith("compare"):
        out = ROOT / ("actor_h8_edge" if mode == "compare" else "actor_h8_selective")
        rows = json.loads((out / "closed_loop.json").read_text())
        other = json.loads((ROOT / "actor_h8_uniform/closed_loop.json").read_text())
        paired = compare(rows, other)
        result = summarize(rows)
        reference = compare(rows, old)
        for key, r in result.items():
            r["vs_uniform"] = paired[key]["vs_base"]
            r["uniform"] = paired[key]["base"]
            r["vs_h4"] = reference[key]["vs_base"]
        (out / "comparison.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        return
    out = ROOT / ("actor_h8_" + mode)
    meta = json.loads((out / "training.json").read_text())
    assert meta["steps"] == 8 and meta["task_reward"]["sampling"] == mode
    assert (
        digest(out / "best.pt") == meta["sha256"] and digest(POLICY) == meta["policy"]
    )
    (out / "runs").mkdir(exist_ok=True)
    rows = [r for r in old if r["mode"] == "base"]
    ids = [r["tid"] for r in rows]
    assert len(set(ids)) == 60
    with ProcessPoolExecutor(12) as pool:
        rows += list(
            pool.map(trial, [(i, m, out) for i in ids for m in ("actor", "masked")])
        )
    (out / "closed_loop.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    report = summarize(rows)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["all"])


if __name__ == "__main__":
    main()
