"""Verify the locked checkpoints and report blind comparisons without reselection."""

import argparse
import json
from pathlib import Path

from compare_transfer import compare


def report(root, evidence):
    lock = json.loads((evidence / "selection.json").read_text())
    manifest = json.loads((evidence / "blind_manifest.json").read_text())
    expected = {(tile["tile"], seed, i) for tile in manifest["tiles"]
                for seed in manifest["seeds"] for i in range(manifest["repeats"])}
    summary = {}
    for name in ["E6", *(m+s for m in ("PPO", "TGI") for s in ("", "-flat", "-nominal", "-fpm"))]:
        data = json.loads((root / f"{name}.json").read_text())
        method, _, mode = name.partition("-")
        if not data["blind_set"] or data["truth"] or data["steps"] != manifest["steps"]:
            raise ValueError(f"Incorrect evaluation mode for {name}")
        if (data["flatten_heights"], data["nominal"], data["force_fpm"]) != (
                mode == "flat", mode == "nominal", mode == "fpm"):
            raise ValueError(f"Incorrect intervention for {name}")
        if method == "E6":
            if data["e6"] != "history":
                raise ValueError("Expected five-frame E6")
        else:
            candidate = next(c for c in lock["candidates"] if c["run"] == lock["selected"][method])
            if data["sha256"] != candidate["sha256"] or data["round"] != candidate["round"]:
                raise ValueError("Candidate changed after lock")
        rows = data["rows"]
        if len(rows) != len(expected) or {(r["tile"],r["seed"],r["repeat"]) for r in rows} != expected:
            raise ValueError(f"Incomplete blind batch for {name}")
        counts = {k: int(sum(r["passed"] for r in rows if r["kind"] == k))
                  for k in sorted({r["kind"] for r in rows})}
        if len(counts) != 6 or any(sum(r["kind"] == k for r in rows) != 20 for k in counts):
            raise ValueError("Expected 20 episodes per family")
        summary[name] = dict(counts=counts, passed=sum(counts.values()), episodes=len(rows),
                             stable=sum(counts.values()) >= .7*len(rows) and min(counts.values()) >= 10)
    pairs = [("E6","PPO"), ("E6","TGI"), ("PPO","TGI")]
    for method in ("PPO", "TGI"):
        pairs.extend([(method+"-flat", method), (method+"-nominal", method+"-fpm"),
                      (method, method+"-fpm")])
    for a,b in pairs:
        result = compare(root/f"{a}.json", root/f"{b}.json")
        (evidence/f"blind_{a}_to_{b}.json").write_text(json.dumps(result, allow_nan=False)+"\n")
    (evidence/"blind_results.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    report(args.root, args.evidence)
