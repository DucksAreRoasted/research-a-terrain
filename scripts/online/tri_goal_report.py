"""Summarize complete matched D8500 route evaluations; reject partial strata."""

import argparse
import json
from pathlib import Path

ROWS = (1, 3, 5, 7, 9)
KINDS = (
    "random_rough",
    "stairs",
    "gaps",
    "stepping_stones",
    "random_boxes",
    "slopes_ridges",
)
MODES = ("d8500", "old_control", "phase", "phase_control")
SHA = "097382c7bf5fdef009908c77f8ad6ce94a6b9092820de482509a1e398effe488"


def aggregate(folder):
    runs = {}
    for row in ROWS:
        data = json.loads((folder / f"row{row}.json").read_text())
        if (data["row"], data["seed"], data["source"]) != (row, 111, SHA):
            raise ValueError(f"Wrong protocol in row {row}")
        for record in data["records"]:
            key = (record["mode"], row, record["kind"], record["trial"])
            if key in runs or not isinstance(record["passed"], bool):
                raise ValueError(f"Invalid or duplicate result {key}")
            runs[key] = record
    keys = {(m, r, k, t) for m in MODES for r in ROWS for k in KINDS for t in range(4)}
    if runs.keys() != keys:
        raise ValueError("Expected four repeats per mode, difficulty and family")
    result = {}
    for mode in MODES:
        result[mode] = {}
        for kind in KINDS:
            by_row = []
            distance = []
            for row in ROWS:
                group = [runs[mode, row, kind, t] for t in range(4)]
                by_row.append(sum(r["passed"] for r in group))
                distance.append(round(sum(r["far"] for r in group) / 4, 3))
            result[mode][kind] = {
                "passed_by_row": by_row,
                "passed_of_20": sum(by_row),
                "mean_farthest_by_row": distance,
            }
        result[mode]["passed_of_120"] = sum(
            d["passed_of_20"] for d in result[mode].values()
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    print(json.dumps(aggregate(p.parse_args().folder), indent=2))
