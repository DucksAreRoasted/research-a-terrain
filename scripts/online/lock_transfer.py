"""Lock one PPO and one TGI candidate from a complete six-family development screen."""

import argparse
import hashlib
import json
from pathlib import Path

from summarize_transfer import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("runs", nargs="+")
    args = p.parse_args()
    candidates = []
    reference = None
    for name in args.runs:
        report = summarize(args.root / "l40" / name)
        sha = report["snapshots"][report["best"]]
        path = args.root / "screen" / f"{name}-{sha}.json"
        data = json.loads(path.read_text())
        if data["sha256"] != sha or any(data.get(k) for k in
            ("blind_set", "truth", "stage", "flatten_heights", "nominal", "force_fpm")):
            raise ValueError(f"Invalid camera screen for {name}")
        rows = data["rows"]
        ids = {(r["tile"], r["seed"], r["repeat"]) for r in rows}
        if len(ids) != 120 or len(rows) != 120 or (reference is not None and ids != reference):
            raise ValueError("Expected the same 120 paired development episodes")
        reference = ids
        kinds = sorted({r["kind"] for r in rows})
        if len(kinds) != 6 or any(sum(r["kind"] == k for r in rows) != 20 for k in kinds):
            raise ValueError("Unbalanced development families")
        counts = {k: int(sum(r["passed"] for r in rows if r["kind"] == k)) for k in kinds}
        candidates.append(dict(run=name, method="PPO" if report["config"].get("physical_ppo") else "TGI",
                               round=report["best"], sha256=sha, counts=counts,
                               passed=sum(counts.values()), worst=min(counts.values()),
                               screen_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    selected = {method: max((c for c in candidates if c["method"] == method),
                            key=lambda c: (c["passed"], c["worst"], c["run"]))["run"]
                for method in ("PPO", "TGI")}
    with args.output.open("x") as out:
        json.dump(dict(selected=selected, candidates=candidates), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
