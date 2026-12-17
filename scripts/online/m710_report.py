"""Matched counts at the root level. Never pool sibling probes as independent trials."""

import numpy as np
import pandas as pd
from m710_collect import ROOT, cases


def main():
    for split in ("check", "confirm"):
        folder = ROOT / split
        rows = []
        for case in cases():
            key = case["case"]
            frame = pd.read_csv(folder / f"{key}.physical.csv").query("0<probe<9")
            y = frame.pivot_table(
                index="trial", columns=["mode", "radius"], values="safe", aggfunc="sum"
            )
            y.columns = [mode + ("+" if r > 0 else "-") for mode, r in y.columns]
            y["zero"] = np.load(folder / f"{key}_0.npz")["safe"].reshape(16, 16).sum(1)
            y["case"] = key
            rows.append(y.reset_index())
        d = pd.concat(rows, ignore_index=True)
        assert d.shape == (80, 7) and not d.isna().any().any()
        d.to_csv(folder / "results.csv", index=False)
        print(split)
        print(d.groupby("case").sum().drop(columns="trial"))
        print(d.drop(columns=["case", "trial"]).sum())
        for a, b in [
            ("local+", "local-"),
            ("live+", "live-"),
            ("local+", "live+"),
            ("local+", "zero"),
        ]:
            diff = d[a] - d[b]
            print(a, b, (diff > 0).sum(), (diff < 0).sum(), (diff == 0).sum())


if __name__ == "__main__":
    main()
