"""Validate and summarize a Git-exported continuous benchmark evidence folder."""

import argparse
import json
from pathlib import Path
from report_parallel_transfer import local


def report(path):
    rows = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
    checks = (path / "checks.log").read_text().splitlines()
    data = {}
    for line in checks:
        if line.startswith("{"):
            try:
                data.update(json.loads(line))
            except ValueError:
                pass
    result = local(path)
    if data.get("priming_worlds_with_contact") != result["settings"]["envs"]:
        raise ValueError("Missing physical contact at priming")
    if abs(data.get("relative_gradient_error", 1)) >= 0.001:
        raise ValueError("Missing graph gradient agreement")
    if rows[-1]["depth_missing_history"] or result["fpm_update_rounds"] != 40:
        raise ValueError("Missing histories or incomplete FPM supervision")
    values = [line.split(",") for line in (path / "gpu.csv").read_text().splitlines()]
    result.update(
        scan_source=json.loads((path / "config.json").read_text())["scan_source"],
        cuda_graph_relative_gradient_error=data["relative_gradient_error"],
        worlds_with_load=data["priming_worlds_with_contact"],
        peak_sampled_card_mib=max(int(x[1]) for x in values),
        physical_valid_fraction=rows[-1]["depth_physical_valid_fraction"],
        missing_history=rows[-1]["depth_missing_history"],
        checkpoint_bytes=int((path / "size").read_text()),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    print(json.dumps(report(p.parse_args().path), indent=2, allow_nan=False))
