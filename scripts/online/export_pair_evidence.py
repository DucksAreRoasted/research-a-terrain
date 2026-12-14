"""Export one row per action pair, retaining counterexamples and prefix reversal times."""

import argparse
import csv
from pathlib import Path

import torch
from audit_paired_returns import landing, pair, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()

    def read(name):
        return torch.load(
            args.directory / (name + ".pt"), map_location="cpu", weights_only=True
        )

    data = read("pairs")
    real = data["real"]
    b = data["batch"]
    land = landing(real, b)
    truth = pair(scores(real, hard=True)["plain"])
    rows = []
    for i, d in enumerate(truth):
        row = dict(
            env=int(b["env"][2 * i]),
            tick=int(b["start"][2 * i]),
            physical_A_minus_B=float(d[-1]),
        )
        for j, letter in enumerate("AB"):
            for key in ("valid", "t", "support"):
                row[letter + "_" + key] = land[key][2 * i + j].item()
        rows.append(row)
    for name in ("legacy-legacy", "g1-legacy", "legacy-g1", "g1-g1"):
        for stage, values in scores(read(name)["pred"]).items():
            for row, d, ref in zip(rows, pair(values), truth, strict=True):
                bad = ((d * ref < 0) & (d.abs() > 1e-5) & (ref.abs() > 1e-5)).nonzero()
                row[name + "_" + stage] = float(d[-1])
                row[name + "_" + stage + "_first_flip"] = (
                    int(bad[0, 0]) + 1 if len(bad) else ""
                )
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
