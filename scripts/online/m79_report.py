"""Compare option rankings per root and directional accuracy before either rollout fails."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/btp/m79")


def read(tag):
    files = list(ROOT.glob("*." + tag + ".csv"))
    assert len(files) == 5
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def main():
    d = read("score")
    assert len(d) == 1120
    y = d.pivot(
        index=["case", "trial", "mode"], columns="sign", values=["score", "safe"]
    )
    gap = y.xs(1, level=1, axis=1) - y.xs(-1, level=1, axis=1)
    eligible = gap.query("safe!=0")
    print(
        pd.crosstab(
            eligible.index.get_level_values("mode"),
            np.sign(eligible.safe * eligible.score),
        )
    )
    print(
        eligible.groupby(["case", "mode"])
        .apply(lambda b: (b.safe * b.score > 0).sum(), include_groups=False)
        .unstack()
    )
    gap.to_csv(ROOT / "ranking.csv")
    sensors = read("sensors")
    same = sensors.query("mode=='live'").merge(
        d.query("mode=='live'"), on=["case", "trial", "sign"], validate="one_to_one"
    )
    np.testing.assert_allclose(same.score_x, same.score_y, atol=1e-5)
    print(sensors.groupby("mode").rms.mean())
    z = sensors.pivot(
        index=["case", "trial", "mode"], columns="sign", values=["score", "safe"]
    )
    delta = z.xs(1, level=1, axis=1) - z.xs(-1, level=1, axis=1)
    q = delta.query("safe!=0")
    print(pd.crosstab(q.index.get_level_values("mode"), np.sign(q.score * q.safe)))
    delta.to_csv(ROOT / "sensor_ranking.csv")
    e = read("err").query("mode!='mj'")
    for axis, bins in [
        ("tick", [0, 4, 8, 12, 16, 24, 40, 65, 120]),
        ("offset", [-31, -6, -1, 1, 4, 9, 19, 39, 89]),
    ]:
        z = e.groupby(["field", "mode", pd.cut(e[axis], bins)], observed=True)[
            ["eligible", "positive", "sse", "alive"]
        ].sum()
        z["hit"] = z.positive / z.eligible
        z["rmse"] = (z.sse / z.alive) ** 0.5
        z.to_csv(ROOT / f"{axis}.csv")
        for field in ("load", "dq", "pos"):
            if axis == "offset" and field != "load":
                continue
            print(
                field,
                z.xs(field)["hit" if field != "pos" else "rmse"].unstack(0).round(3),
            )


if __name__ == "__main__":
    main()
