"""Common-mode drift versus the paired response to changing the prefix."""

import numpy as np
import pandas as pd
from m714_report import ROOT, feasible, read


def audit():
    d, x = read()
    x = x[:, :, d.kind.ne("stairs").to_numpy(), :, 1:9]
    rows = []
    for tick in (1, 4, 8, 12, 16, 20, 25, 32, 40, 50, 75, 100):
        v = x[tick - 1]
        pair = (x[:tick, 0, ..., 9].max(0) == 0).all(1)
        for name, cols, scale in [
            ("position_mm", slice(0, 3), 1000),
            ("joint_rad_s", slice(11, 23), 1),
        ]:
            y = v[..., cols]
            delta = y[:, :, 1] - y[:, :, 0]

            def length(a, pair=pair, scale=scale):
                return np.median(np.linalg.norm(a[pair], axis=-1)) * scale

            signal = length(delta[0])
            for k, mode in enumerate(["closed", "targets", "measured"], 1):
                rows.append(
                    [
                        tick,
                        name,
                        mode,
                        pair.sum(),
                        signal,
                        length(delta[k] - delta[0]),
                        length((y[k] - y[0]).swapaxes(1, 2)),
                    ]
                )
    data = pd.DataFrame(
        rows,
        columns=[
            "tick",
            "feature",
            "mode",
            "pairs",
            "signal",
            "response_error",
            "drift",
        ],
    )
    data.to_csv(ROOT / "signal.csv", index=False)
    print(data.query("feature=='position_mm' and tick in (8,16,25,50)").round(3))
    success = feasible(x)
    for k in range(4):
        print(
            k,
            "options",
            success[k].sum(),
            "fp",
            (success[k] & ~success[0]).sum(),
            "fn",
            (~success[k] & success[0]).sum(),
        )


if __name__ == "__main__":
    audit()
