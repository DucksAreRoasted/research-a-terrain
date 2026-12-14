"""P24. Diagnose time coverage and replay privileged choices on permuted physics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["split", "trial", "tile", "cm"]
SCORES = ["wm", "p10", "p20", "p30"]


def prepare(data):
    d = data.loc[data.cm.ne(0)].sort_values(KEY + ["pulse"]).reset_index(drop=True)
    if d.duplicated(KEY + ["pulse"]).any() or not d.groupby(KEY).size().eq(6).all():
        raise ValueError("Expected five candidates and one duplicate")
    np.testing.assert_array_equal(d.pulse, np.tile(np.arange(6), len(d) // 6))
    if not np.isfinite(d[SCORES]).all().all():
        raise ValueError("Missing forecast")
    return d


def matrix(d, field):
    return d[field].to_numpy().reshape(-1, 6)[:, :5]


def pick(a, ids):
    return a[np.arange(len(ids)), ids]


def oracle(d, base, strict, min_mm):
    """Future labels are intentionally confined to the discovery run."""
    slip = matrix(d, "post_mm")

    def diff(field):
        a = matrix(d, field)
        return a - pick(a, base)[:, None]

    eligible = matrix(d, "passed192") & (diff("side") == 0) & (diff("load_ms") >= -10)
    eligible &= (diff("post_mm") <= -min_mm) & (diff("post_mm") < 0)
    if strict:
        eligible &= (diff("gain32") >= 0) & (diff("gain192") >= 0)
    return np.where(eligible.any(1), np.where(eligible, slip, np.inf).argmin(1), base)


def evaluate(train, test):
    pd.testing.assert_frame_equal(
        train[KEY + ["pulse"] + SCORES], test[KEY + ["pulse"] + SCORES]
    )
    score = train[SCORES].mean(axis=1).to_numpy().reshape(-1, 6)[:, :5]
    base = score.argmax(1)
    out = train.iloc[::6][KEY].reset_index(drop=True)
    out["base"] = base
    t = pick(matrix(train, "first_ms"), base)
    out["ms"] = t
    out["coverage"] = np.select(
        [t <= 540, t < 640, np.isfinite(t)], ["full", "partial", "late"], "miss"
    )
    out["all_full"] = (matrix(train, "first_ms") <= 540).all(1).astype(int)
    out["base_valid"] = np.isfinite(pick(matrix(train, "post_mm"), base)).astype(int)
    for name, ids in [
        ("raw", matrix(train, "wm").argmax(1)),
        ("free", oracle(train, base, False, 1)),
        ("strict", oracle(train, base, True, 1)),
        ("strict2", oracle(train, base, True, 2)),
    ]:
        z = out.copy()
        z["rule"] = name
        z["chosen"] = ids
        z["changed"] = (ids != base).astype(int)
        z["rank"] = 1 + (score > pick(score, ids)[:, None]).sum(1)
        for k in [
            "post_mm",
            "post10",
            "post40",
            "gain32",
            "gain192",
            "passed192",
            "load_ms",
            "overhang",
            "side",
            "hit",
        ]:
            a = matrix(test, k).astype(float)
            z[k] = pick(a, ids) - pick(a, base)
        z["discovery"] = pick(matrix(train, "post_mm"), ids) - pick(
            matrix(train, "post_mm"), base
        )
        z["confirmed"] = (
            (z.post_mm <= (-2 if name == "strict2" else -1))
            & (z.side == 0)
            & (z.load_ms >= -10)
            & (z.gain32 >= 0)
            & (z.gain192 >= 0)
            & pick(matrix(test, "passed192"), ids)
        ).astype(int)
        yield z


def report(data):
    a, b = [prepare(data[data.run == r]) for r in ["first", "repeat"]]
    for run, x, y in [("first", a, b), ("repeat", b, a)]:
        for d in evaluate(x, y):
            for terrain, g in [("boxes", d[d.tile >= 2]), ("stairs", d[d.tile < 2])]:
                for label, s in [
                    ("all", g),
                    *g.groupby("coverage"),
                    *g.groupby("split"),
                ]:
                    if s.empty:
                        continue
                    m = s[s.changed == 1]
                    yield dict(
                        discovery_run=run,
                        terrain=terrain,
                        group=label,
                        rule=s.rule.iloc[0],
                        n=len(s),
                        base_valid=s.base_valid.sum(),
                        all_full=s.all_full.sum(),
                        changed=len(m),
                        confirmed=m.confirmed.sum(),
                        pairs=s.post_mm.count(),
                        changed_pairs=m.post_mm.count(),
                        same_side=(m.side == 0).sum(),
                        top2=(m["rank"] <= 2).sum(),
                        gained=(s.passed192 > 0).sum(),
                        lost=(s.passed192 < 0).sum(),
                        templates=m.groupby(["split", "tile"]).ngroups,
                        **{
                            k: s[k].mean()
                            for k in [
                                "discovery",
                                "post_mm",
                                "post10",
                                "post40",
                                "gain32",
                                "gain192",
                                "load_ms",
                                "overhang",
                                "hit",
                            ]
                        },
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.source, float_precision="round_trip")
    pd.DataFrame(report(data)).to_csv(args.out, index=False, float_format="%.9g")
