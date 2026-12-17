"""Report paired tests at the trial level, keeping tied directions explicit."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/btp/m77")
KEYS = ["case", "trial", "leg", "probe"]


def read(suffix):
    files = sorted(ROOT.glob(f"*.{suffix}.csv"))
    assert len(files) == 5
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def main():
    d = read("paired")
    assert not d.duplicated(KEYS + ["radius"]).any()
    assert len(d) == 6400
    z = d.query("radius==0")
    old = pd.concat(
        [pd.read_csv(ROOT.parent / "m76" / f"{key}.csv") for key in z.case.unique()]
    ).query("offset==0")
    a = z.merge(old, on=KEYS, validate="one_to_one")
    assert len(a) == len(z)
    print(
        "original WM delta", abs(a.soft - a.wm_soft).max(), (a.pred != a.wm_safe).sum()
    )
    checks = read("checks").query("0<probe<9")
    assert len(checks) == 3 * len(z)
    check = z.merge(checks.query('group=="repeat"'), on=KEYS, validate="one_to_one")
    print("repeat flips", (check.safe_x != check.safe_y).sum())
    b = d.groupby(["case", "trial", "radius"])[
        ["grad", "safe", "wm_safe", "wm_soft", "mj_soft", "stable", "c1", "c3", "fall"]
    ].mean()
    assert len(b) == 400
    b.to_csv(ROOT / "trials.csv")
    print(b.groupby("radius").mean().to_string())
    print(d.groupby(["case", "radius"]).safe.sum().unstack())
    print(checks.groupby(["case", "group"]).safe.sum().unstack())
    print(checks.groupby("group").safe.sum())
    extra = checks.groupby(["case", "trial", "group"]).safe.mean().unstack()
    zero = b.xs(0, level="radius")
    print("zero, tiny", zero.grad.eq(0).sum(), zero.grad.lt(1e-6).sum())
    print("state counts", zero.groupby("case").grad.agg(["median", "min", "max"]))

    def stats(delta):
        return (int((delta > 0).sum()), int((delta < 0).sum()), int((delta == 0).sum()))

    for r in [0.02, 0.08]:
        pos, neg = (b.xs(x, level="radius") for x in (r, -r))
        gap = pos - neg
        print(r, "vs zero", stats(pos.safe - zero.safe), "vs minus", stats(gap.safe))
        print("soft wm, mj", stats(gap.wm_soft), stats(gap.mj_soft))
        print("hard wm", stats(gap.wm_safe))
        print("wm soft improved vs zero", stats(pos.wm_soft - zero.wm_soft))
        print(
            "wm soft increases but mj safe decreases",
            (gap.wm_soft.gt(0) & gap.safe.lt(0)).sum(),
        )
        different = gap.safe.ne(0)
        for col in ("wm_soft", "mj_soft", "wm_safe"):
            print("direction", r, col, stats((gap.safe * gap[col])[different]))
        print("wm soft vs mj soft vs mj hard")
        print(pd.crosstab(np.sign(gap.wm_soft), np.sign(gap.safe)))
        print(pd.crosstab(np.sign(gap.mj_soft), np.sign(gap.safe)))
        print(gap.groupby("case").mean().to_string())
        if r == 0.08:
            for col in extra:
                print(col, stats(pos.safe - extra[col]))
    files = sorted((ROOT / "delayed").glob("*.paired.csv"))
    if files:
        assert len(files) == 2
        late = pd.concat([pd.read_csv(p) for p in files])
        assert len(late) == 2560
        print("delayed", late.groupby(["case", "radius"]).safe.sum().unstack())
        identical = late.query("radius==0").merge(z, on=KEYS, validate="one_to_one")
        assert len(identical) == 512
        print("delayed zero changes", (identical.safe_x != identical.safe_y).sum())
        print(
            "delayed zero WM delta",
            abs(identical.wm_soft_x - identical.wm_soft_y).max(),
        )
    print("controls", read("controls").groupby("radius").safe.mean())


if __name__ == "__main__":
    main()
