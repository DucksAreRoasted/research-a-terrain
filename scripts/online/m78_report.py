"""Separate physical action choice from scoring a frozen set of directions."""

from pathlib import Path

import pandas as pd

ROOT = Path("results/btp/m78")
keys = ["case", "trial", "radius"]


def read(path, pattern, n):
    files = sorted(path.glob(pattern))
    assert len(files) == n, files
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def regress():
    orig = read(ROOT.parent / "m77", "*.paired.csv", 5).query("abs(radius)==.08")
    orig = orig.groupby(keys)[["safe", "wm_soft", "grad"]].mean().reset_index()
    mj = read(ROOT, "*.physical.csv", 10).query("0<probe<9")
    assert len(mj) == 7680
    mj = mj.groupby(keys + ["mode"]).safe.mean().reset_index()
    wm = read(ROOT, "*.wm.csv", 10)
    fixed = wm.query('probes=="fixed"').merge(
        orig[keys + ["safe"]], on=keys, validate="many_to_one"
    )
    new = wm.query('probes=="new"').merge(mj, on=keys + ["mode"], validate="one_to_one")
    x = pd.concat(
        [
            fixed,
            new,
            orig.assign(mode="original", probes="fixed"),
            orig.assign(mode="original", probes="new"),
        ],
        ignore_index=True,
    )
    assert len(x) == 1280 and not x.isna().any().any()
    x.to_csv(ROOT / "directions.csv", index=False)
    out = []
    for (mode, probe), data in x.groupby(["mode", "probes"]):
        pivot = data.pivot(
            index=["case", "trial"],
            columns="radius",
            values=["safe", "wm_soft", "grad"],
        )
        gap = pivot.xs(0.08, axis=1, level=1) - pivot.xs(-0.08, axis=1, level=1)
        y = gap.wm_soft * gap.safe
        out.append(
            [
                mode,
                probe,
                int((gap.safe != 0).sum()),
                int((y > 0).sum()),
                int((y < 0).sum()),
                int((gap.safe > 0).sum()),
                int((gap.safe < 0).sum()),
                int(pivot["safe"][0.08].sum() * 16),
                int(pivot["safe"][-0.08].sum() * 16),
                int((pivot["grad"][0.08] == 0).sum()),
            ]
        )
    df = pd.DataFrame(
        out,
        columns=[
            "mode",
            "probe",
            "changed",
            "correct",
            "wrong",
            "wins",
            "losses",
            "plus",
            "minus",
            "zero_grad",
        ],
    )
    print(df.to_string(index=False))
    print(
        x.query('probes=="new"')
        .groupby(["case", "mode", "radius"])
        .safe.sum()
        .unstack()
        * 16
    )
    df.to_csv(ROOT / "regression.csv", index=False)


def metrics():
    d = read(ROOT, "holdout_eval_*.csv", 3)
    assert len(d) == 3 * 4 * 6 * 8

    def summarize(cols):
        x = d.groupby([*cols, "mode"]).agg(
            {"diff_mse": "mean", "abs_mse": "mean", "sum_cos": "sum", "n": "sum"}
        )
        r = x[["diff_mse", "abs_mse"]].pow(0.5)
        r["cos"] = x.sum_cos / x.n
        for field in ["diff_mse", "abs_mse"]:
            ref = r[field].unstack().original
            r[field + "_pct"] = 100 * (r[field].unstack().div(ref, axis=0) - 1).stack()
        return r.rename(columns=lambda c: c.replace("mse", "rmse"))

    overall = summarize(["key"])
    print(overall.round(5).to_string())
    overall.to_csv(ROOT / "metrics.csv")
    terrain = summarize(["kind", "key"])
    terrain.to_csv(ROOT / "terrain.csv")
    print(terrain.xs("transfer", level="key").round(4))
    for mode in ["absolute", "paired", "anchor"]:
        t = read(ROOT, f"{mode}_1????.csv", 3).seconds
        print(mode, 1000 * t.median(), 1000 * t.quantile(0.9))


if __name__ == "__main__":
    metrics()
    regress()
