"""Summarize paired physical metrics and per-episode changes on validation."""

import json

import numpy as np

from experiments.world_model.train_multistep import OUT, RUN
from scripts.collect_world_model import digest


def metrics(row):
    p = row["state"]["p95"]
    return {
        "windows": row["steps"],
        "position_mm": 1000 * p["position_m"],
        "angle_deg": float(np.degrees(p["rotation_rad"])),
        "sole_mm": 1000 * row["sole_m"]["p95"],
        "contact_f1": row["contact"]["f1"],
        "switch_f1": row["switches"]["f1"],
        "passed": row["passed"],
    }


def main():
    base = json.loads((OUT / "report.json").read_text())
    info = json.loads((RUN / "training.json").read_text())
    assert base["sha256"] == info["frozen"] == digest(OUT / "epoch43.pt")
    report = {"thresholds": base["thresholds"], "groups": {}, "paired": {}}
    with np.load(OUT / "endpoints.npz") as f:
        idx = (f["h"] == 8) & f["zone"][f["start"]]
        tid = f["terrain"][f["start"][idx]]
        baseline = np.linalg.norm(f["foot_delta"][idx], axis=-1)
    for tag in ("frozen", "h2", "h4", "h8"):
        r = (
            base
            if tag == "frozen"
            else json.loads((RUN / tag / "report.json").read_text())
        )
        assert r["thresholds"] == base["thresholds"] and r["rows"] == base["rows"]
        if tag != "frozen":
            assert r["sha256"] == digest(RUN / f"{tag}.pt")
            with np.load(RUN / tag / "endpoints.npz") as f:
                foot = np.linalg.norm(f["foot_delta"][idx], axis=-1)
            # Within-episode P95, assigning one vote per trajectory.
            change = {
                name: float(
                    1000
                    * (
                        np.percentile(foot[tid == name], 95)
                        - np.percentile(baseline[tid == name], 95)
                    )
                )
                for name in np.unique(tid)
            }
            report["paired"][tag] = {
                "h8_obstacle_episode_sole_p95_change_mm": change,
                "improved": sum(v < 0 for v in change.values()),
                "episodes": len(change),
            }
        for k, v in r["groups"].items():
            group = report["groups"].setdefault(k, {})
            group[tag] = {
                "prefix": v["prefix"],
                "curve": {h: metrics(row) for h, row in v["curve"].items()},
            }
            for h, row in v["curve"].items():
                assert row["steps"] == base["groups"][k]["curve"][h]["steps"]
    (RUN / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for k, v in report["groups"].items():
        print(
            k,
            [
                (name, g["prefix"], round(g["curve"]["8"]["sole_mm"], 2))
                for name, g in v.items()
            ],
        )


if __name__ == "__main__":
    main()
