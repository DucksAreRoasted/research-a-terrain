"""Record physical validation rollouts, with M7.0 continuity and exact MuJoCo playback."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from evaluate_btp import load_policy
from m7_continuity import physical, stack
from m7_events import continuity, events, lanes
from report_m5 import summarize
from train_terrain_wm import evaluate


def measure(z):
    stats = []
    for j, d in lanes(z):
        ev = events(d)
        results = []
        for i, (_, f, u, strong) in enumerate(ev):
            if strong and 1.6 <= d["foot"][u, f, 0] < 6.4 and not d["bad"][u]:
                count, stop = continuity(ev, i, d)
                results.append({"tick": u, "foot": f, "count": count, "stop": stop})
        stats.append(results)
    return stats


class Trace:
    def __init__(self, path):
        self.path = path
        self.row = None
        self.records = []
        self.scores = []

    def finish(self):
        if not self.records:
            return
        z = stack(self.records)
        self.scores.extend(measure(z))
        if self.row == 9:
            np.savez(
                self.path / "motion.npz",
                qpos=z["qpos"],
                load=z["load"],
                active=z["active"],
                pos=z["pos"],
            )
        self.records.clear()

    def __call__(self, row, e, geo, raw, command, active, out):
        if self.row != row:
            self.finish()
            self.row = row
            if row == 9:
                mj.mj_saveModel(e.model, str(self.path / "course.mjb"), None)
        self.records.append(
            dict(
                physical(e, geo, out),
                raw=raw.clone(),
                cmd=command.clone(),
                active=active.clone(),
                qpos=e.qpos.clone(),
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("directory", type=Path)
    a = parser.parse_args()
    a.directory.mkdir(exist_ok=True, parents=True)
    cp = torch.load(a.weights, map_location="cpu", weights_only=True)
    actor, body = load_policy(cp, "cuda")
    trace = Trace(a.directory)
    rows = evaluate(
        actor,
        dict(cp["config"], m6=True),
        [1, 3, 5, 7, 9],
        1050,
        111,
        repeats=4,
        actor_observation="pstm",
        pstm_backend="gpu",
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        fpm_active=True,
        btp=body,
        physical_trace=trace,
    )
    trace.finish()
    assert len(rows) == len(trace.scores) == 120
    result = {
        "round": cp["round"],
        "seed": 111,
        "summary": summarize(rows),
        "outcomes": rows,
        "anchors": trace.scores,
    }
    (a.directory / "evaluation.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(sum(x["passed"] for x in rows), len(rows))


if __name__ == "__main__":
    main()
