"""Audit a frozen M5 checkpoint, including where the pelvis crosses each gate."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from evaluate_btp import load_policy
from train_terrain_wm import evaluate, stage_specs

from research_a.online.terrain_course import stage_patch


def summarize(rows):
    report = {}
    for field in ("kind", "task"):
        for value in sorted({x[field] for x in rows}):
            group = [x for x in rows if x[field] == value]
            item = {
                "n": len(group),
                "passed": sum(x["passed"] for x in group),
                "fell": sum(x["fell"] for x in group),
                "exited": sum(x["exited"] for x in group),
            }
            report[value] = item
            if field == "task":
                complete = [x for x in group if x["tracked_steps"] >= 75]
                item["window"] = len(complete)
                if complete:
                    for key in ("target_abs", "signed_response", "body_mae"):
                        item[key] = [
                            mean(x[key][i] for x in complete) for i in range(3)
                        ]
                    if value != "curve":
                        axis = {"reverse": 0, "strafe": 1, "pivot": 2}[value]
                        good = [
                            x
                            for x in complete
                            if x["signed_response"][axis] >= 0.5 * x["target_abs"][axis]
                        ]
                        item.update(
                            half_speed=len(good),
                            half_and_finish=sum(x["passed"] for x in good),
                        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cp = torch.load(args.weights, map_location="cpu", weights_only=True)
    assert cp["config"]["m5"] and cp["run"]["eval_repeats"] == 4
    run = cp["run"]
    actor, btp = load_policy(cp, "cuda")
    samples = defaultdict(list)

    def record(row, xy, command, velocity, active, mix):
        samples[row].append(
            torch.cat((xy, command, velocity, active[:, None], mix[:, None]), 1)
        )

    rows = evaluate(
        actor,
        cp["config"],
        run["eval_rows"],
        run["episode_steps"],
        run["eval_seed"],
        repeats=run["eval_repeats"],
        actor_observation="pstm",
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        btp=btp,
        m5_trace=record,
    )
    summary = summarize(rows)
    gates = []
    slow, fast = [], []
    drift = []
    for row, frames in samples.items():
        data = torch.stack(frames).cpu()
        for j in range(18, 24):
            pivot = data[:, j]
            xy = pivot[(pivot[:, 8] > 0) & (pivot[:, 9] >= 0.9999), :2]
            if len(xy) >= 75:
                drift.append(float((xy - xy[0]).norm(dim=1).max()))
        specs = list(stage_specs("D", "validation", [row], box_layout="v2", m5=True))
        for i, (_, cfg) in enumerate(specs):
            valid = data[:, i, 8].bool()
            curve = data[:, i][valid]
            for low, high, samples_out in ((0.25, 0.46, slow), (0.58, 0.85, fast)):
                sel = curve[(curve[:, 2] >= low) & (curve[:, 2] < high)]
                if len(sel):
                    samples_out.append(sel[:, [2, 5]])
            if cfg.kind != "random_boxes":
                continue
            parts, _ = stage_patch(cfg)
            for j in range(i, data.shape[1], len(specs)):
                xy = data[:, j, :2][data[:, j, 8].bool()]
                for k in range(4):
                    a, b = parts[3 + 2 * k : 5 + 2 * k]
                    x = float(a.top[:, 0].mean())
                    lo, hi = float(a.top[:, 1].max()), float(b.top[:, 1].min())
                    at = (xy[:, 0] >= x).nonzero()
                    if len(at):
                        y = float(xy[int(at[0, 0]), 1])
                        gates.append(
                            {
                                "row": row,
                                "trial": j // 6,
                                "gate": k + 1,
                                "y": y,
                                "lo": lo,
                                "hi": hi,
                                "inside": lo <= y <= hi,
                            }
                        )
    if drift:
        summary["pivot_max_drift_m_mean"] = mean(drift)
    summary["gates"] = {
        "reached": len(gates),
        "inside": sum(g["inside"] for g in gates),
    }
    for key, values in (("slow", slow), ("fast", fast)):
        if values:
            summary[key] = torch.cat(values).mean(0).tolist()
    from probe_m5_stair_retreat import evaluate_retreat

    stairs = evaluate_retreat(cp, actor, btp)
    summary["stair_retreat"] = stairs["summary"]
    args.output.write_text(
        json.dumps(
            {
                "summary": summary,
                "gates": gates,
                "outcomes": rows,
                "stair_trials": stairs["outcomes"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
