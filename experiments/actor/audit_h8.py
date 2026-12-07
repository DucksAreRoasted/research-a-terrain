"""Check realized foot support under closed-loop policies, one vote per course."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.actor.audit_reward import replay
from experiments.actor.touchdown_report import bootstrap
from scripts.collect_world_model import ROOT


def metrics(row):
    a = row["events"]
    assert a
    return [
        np.mean([e["support"] for e in a]),
        np.mean([e["edge_risk"] for e in a]),
        row["task_per_step"],
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selective", action="store_true")
    selective = parser.parse_args().selective
    folder = ROOT / ("actor_h8_selective" if selective else "actor_h8_edge")
    old = json.loads((ROOT / "actor_reward_v2/audit_actor_reward_v2.json").read_text())[
        "runs"
    ]
    data = {
        "h4": [r for r in old if r["mode"] == "actor"],
        "base": [r for r in old if r["mode"] == "base"],
    }
    if selective:
        data = json.loads((ROOT / "actor_h8_edge/actual_contacts.json").read_text())[
            "runs"
        ]
    with ProcessPoolExecutor(12) as pool:
        for mode in ("selective",) if selective else ("edge", "uniform"):
            out = ROOT / ("actor_h8_" + mode)
            rows = json.loads((out / "closed_loop.json").read_text())
            replayed = list(
                pool.map(replay, [(out, r) for r in rows if r["mode"] != "base"])
            )
            for key in ("actor", "masked"):
                data[mode + "_" + key] = [r for r in replayed if r["mode"] == key]
    ids = sorted(r["tid"] for r in data["base"])
    values = {}
    for name, rows in data.items():
        assert sorted(r["tid"] for r in rows) == ids
        values[name] = np.array(
            [metrics(r) for r in sorted(rows, key=lambda r: r["tid"])]
        )
    stats = {k: v.mean(0).tolist() for k, v in values.items()}
    target = "selective_actor" if selective else "edge_actor"
    paired = {
        k: bootstrap(values[target] - v, ids).tolist()
        for k, v in values.items()
        if k != target
    }
    print(stats, paired)
    (folder / "actual_contacts.json").write_text(
        json.dumps(
            dict(
                fields=["support", "edge_risk", "task_per_step"],
                means=stats,
                target=target,
                paired=paired,
                runs=data,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
