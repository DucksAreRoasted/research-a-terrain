"""Paired transitions with a separate summary per procedural map seed."""

import numpy as np
import pandas as pd
from m711_report import ROOT as BANK
from m711_report import outcomes
from m713_blind import BLIND
from m713_route import DEV, ROOT
from scipy.stats import binomtest


def report(sources, name):
    frames = []
    for source in sources:
        seed = source[2]
        variants = {"m6": "", "m711": "distill_", "m713": "routed_"}
        if name == "repeat":
            variants = {
                "m6": "",
                "m711": "distill_",
                "repeat6": "recheck6_",
                "repeat711": "recheck711_",
            }
        if name == "blind":
            variants["fixed"] = "fixed713_"
        df = None
        for model, tag in variants.items():
            path = BANK / f"{tag}{seed}.npz"
            table = outcomes(path)
            with np.load(path) as z:
                assert not (table.passed & table.fail).any()
                start = z["start"] if "start" in z else z["raw"][0]
                if model == "m6":
                    ref = start
                    routes = z["route"]
                np.testing.assert_array_equal(ref, start)
                np.testing.assert_array_equal(routes, z["route"])
                assert np.isfinite(z["position"] if "position" in z else z["raw"]).all()
            if df is None:
                df = table[["kind", "lane", "task"]].copy()
                df["seed"] = seed
            df[model] = np.select(
                [table.passed, table.fail], ["pass", "fail"], default="timeout"
            )
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(ROOT / f"{name}_pairs.csv", index=False)
    print(name)
    for outcome in ["pass", "fail", "timeout"]:
        mat = d[list(variants)].eq(outcome)
        print(outcome, mat.sum().tolist())
        if outcome == "pass":
            print(mat.groupby(d.kind).sum())
            print(mat.groupby(d.seed).sum())
        if name == "repeat":
            for k in ["6", "711"]:
                print(k, "flips", (mat["m" + k] != mat["repeat" + k]).sum())
            continue
        for model in variants:
            if model == "m713":
                continue
            a = (~mat[model] & mat.m713).sum()
            b = (mat[model] & ~mat.m713).sum()
            print(model, a, b, binomtest(a, a + b).pvalue if a + b else 1)
    if name != "repeat":
        print(pd.crosstab(d.m6, d.m713))


if __name__ == "__main__":
    report(DEV, "dev")
    report(BLIND, "blind")
