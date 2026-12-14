"""Verify the two D8500 continuations and compare ordered EMA evaluation outcomes."""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = "adbcdbceb8856490f9765949824081facf144799a3969f932229b6d621e07420"


def read(group, name):
    return json.loads((ROOT / group / name).read_text())


def training(group):
    rows = [json.loads(line) for line in (ROOT / group / "metrics.jsonl").read_text().splitlines()]
    assert [r["round"] for r in rows] == list(range(8501, 9001))
    assert all(r["depth_missing_history"] == 0 and r["horizon"] == 32
               and math.isfinite(r["actor_loss"]) for r in rows)
    assert rows[-1]["actor_updates"] == 8700
    pairs = sum(r.get("tri_pairs", 0) for r in rows)
    assert bool(pairs) == (group == "B")
    cost = [x["time_s"] - y["time_s"] for x, y in zip(rows[10:], rows[9:])]
    return dict(pairs=pairs, patch_pairs=sum(r.get("tri_patch_pairs", 0) for r in rows),
                time_s=rows[-1]["time_s"], median_step_s=statistics.median(cost),
                changed=sum(r.get("tri_gradient_change", 0) > 0 for r in rows))


def details(rows):
    landings = sum(r["steps_with_load"] for r in rows)
    edge = sum(r["low_coverage_steps"] for r in rows)
    return dict(falls=sum(r["fell"] for r in rows), exits=sum(r["exited"] for r in rows),
                landings=landings, low_coverage=edge, low_rate=edge / landings,
                farthest_m=statistics.mean(r["farthest_m"] for r in rows))


def main():
    for line in (ROOT / "checksums").read_text().splitlines():
        digest, name = line.split()
        if name.endswith((".json", ".jsonl")):
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    a, b = [read(g, "config.json") for g in "AB"]
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert diff <= {"output", "tri_weight", "tri_scene_sha256", "training_source_sha256"}, diff
    assert a["checkpoint_sha256"] == PARENT
    assert a["training_source_sha256"] == "8eb2992c6eeb04058e809b7a2bc1b2d513b7eb2cc7bbbda014041a82645fac3e"
    assert b["training_source_sha256"] == "9519ccbcf542371d898a8fd62687f3bb64fb73edc29d255d38cb642289e491b1"
    assert (a["tri_weight"], b["tri_weight"], a["tri_pairs"], a["envs"],
            a["recovery_weight"], a["actor_horizon"]) == (0, .25, 16, 4096, 0, 32)
    assert a["eval_rows"] == [1, 3, 5, 7, 9] and a["eval_repeats"] == 4
    assert (a["seed"], a["eval_seed"], a["cold_pilot"]) == (109, 111, False)
    data = {g: training(g) for g in "AB"}
    def history(folder):
        return list(map(json.loads, (ROOT / folder / "metrics.jsonl").read_text().splitlines()))

    eager, graph = history("eager/B"), history("B")
    assert [r["round"] for r in eager] == [r["round"] for r in graph[:209]]
    data["captured"] = sum(r["tri_graph_captured"] for r in graph)
    assert data["captured"] == 498
    for key, rows in [("eager", eager), ("graph", graph[:209])]:
        data[key] = statistics.median(x["time_s"] - y["time_s"]
                                      for x, y in zip(rows[10:], rows[9:]))
    data["speedup"] = data["eager"] / data["graph"]
    x, y = [read(g, "eval_9000.json")["outcomes"] for g in "AB"]
    assert len(x) == len(y) == 120
    for u, v in zip(x, y):
        assert all(u[k] == v[k] for k in ["patch", "kind", "difficulty"])
    for kind in sorted({v["kind"] for v in x}) + ["all"]:
        sample = [(u, v) for u, v in zip(x, y) if kind in ("all", u["kind"])]
        assert len(sample) == (120 if kind == "all" else 20)
        flags = [(u["passed"], v["passed"]) for u, v in sample]
        data[kind] = dict(n=len(sample), A=sum(u for u, v in flags), B=sum(v for u, v in flags),
                          gain=flags.count((False, True)), loss=flags.count((True, False)),
                          details=[details(col) for col in zip(*sample)])
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
