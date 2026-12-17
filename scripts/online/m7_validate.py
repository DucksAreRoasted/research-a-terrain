"""Lock one intervention per timing before testing on fresh paired perturbations."""

import numpy as np
import pandas as pd
from m7_forks import OUT, cases, chunk


def run():
    d = pd.read_csv(OUT / "paired.csv")
    sel = (
        d.query("fail==1 and 0<p<9")
        .groupby(["step", "row", "lane", "mode", "p"])
        .mjSafe3.agg(["first", "sum"])
        .reset_index()
    )
    sel = (
        sel.query("first==1")
        .sort_values(["sum", "p"], ascending=[False, True])
        .drop_duplicates(["step", "row", "lane", "mode"])
    )
    sel.to_csv(OUT / "selection.csv", index=False)
    for (step, row), a in sel.groupby(["step", "row"]):
        z = dict(np.load(OUT / f"{step}_{row}.npz"))
        ref = {(x[0], x[6]): x for x in cases(z)}
        group = [ref[j, m] for j, m in zip(a.lane, a["mode"])]
        path = OUT / f"check_{step}_{row}.npz"
        if not path.exists():
            chunk(step, row, z, group, path, validate=a.p.values)


if __name__ == "__main__":
    run()
