"""Aggregate paired route probes. Metrics stop at first termination."""

import csv
import sys
from pathlib import Path

import numpy as np

routes = (
    "straight",
    "s_mild",
    "s_sharp",
    "turns",
    "sidestep",
    "diagonal",
    "stop_go",
    "fast_s",
)
groups = (
    "random_rough",
    "stairs",
    "gaps",
    "stepping_stones",
    "random_boxes",
    "slopes_ridges",
)


def read(root, arm, level):
    with np.load(root / f"{arm}_{level}.npz") as f:
        return dict(f)


def analyze(z, flat, arm, level):
    rows = []
    for i, route in enumerate(z["routes"]):
        data = z["data"][:, i]
        a = data[data[:, 0] > 0]
        n = len(a)
        ref = z["ref"][:n, i]
        assert np.isfinite(a).all() and not data[n:, 0].any()
        y = np.abs(a[:, 5] - ref[:, 1])
        yaw = np.abs(np.rad2deg(a[:, 7]))
        struck = a[:, 11:13].astype(bool) & (a[:, 4:5] > 1.55)
        sole = a[:, 13:15][struck]
        row = {
            "arm": arm,
            "level": level,
            "kind": z["kind"][i],
            "route": routes[route],
            "world": i,
            "sign": z["signs"][i],
            "finish": int(a[-1, 1]),
            "fell": int(a[-1, 2]),
            "exit": int(a[-1, 3]),
            "duration": n * 0.02,
            "distance": a[:, 4].max(),
            "y_cm": y.mean() * 100,
            "y95_cm": np.percentile(y, 95) * 100,
            "yaw_deg": yaw.mean(),
            "speed_mae": np.linalg.norm(a[:, 9:11] - ref[:, 3:5], axis=1).mean(),
            "tracked": int(a[-1, 1] and y.mean() <= 0.15 and yaw.mean() <= 10),
            "landings": len(sole),
            "low": int((sole < 0.75).sum()),
            "coverage_sum": sole.sum(),
            "head_rms": a[:, 8].mean(),
            "lead_s": None,
        }
        for j, k in enumerate((8, 16, 32, 48, 64)):
            err = None
            if n > k and arm != "D":
                d = a[k:, 4:6] - a[:-k, 4:6]
                c, s = np.cos(a[:-k, 6]), np.sin(a[:-k, 6])
                local = np.stack(
                    (c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0]), 1
                )
                err = (
                    100
                    * np.linalg.norm(
                        local - a[:-k, 18 + j * 3 : 20 + j * 3], axis=1
                    ).mean()
                )
            row[f"xy{k}_cm"] = err
        # Same-policy flat reference. First persistent action divergence before
        # the pelvis crosses the first stair riser, not a foot-contact timestamp.
        if level and row["kind"] == "stairs":
            edge = z["edge"][i] - 0.30
            cross = np.flatnonzero(a[:, 4] >= edge)
            if len(cross) and cross[0] >= 3 and flat["data"][cross[0] - 1, i, 0]:
                end = cross[0]
                delta = a[:end, 33:] - flat["data"][:end, i, 33:]
                above = np.sqrt(np.mean(delta**2, axis=1)) > 0.05
                hits = np.flatnonzero(above[:-2] & above[1:-1] & above[2:])
                row["lead_s"] = (end - int(hits[0])) * 0.02 if len(hits) else 0.0
        rows.append(row)
    return rows


def write(file, rows):
    with file.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows):
    def total(k):
        return sum(r[k] for r in rows)

    def avg(k):
        values = [r[k] for r in rows if r[k] is not None]
        return round(float(np.mean(values)), 3) if values else None

    n = total("landings")
    return dict(
        n=len(rows),
        finish=total("finish"),
        tracked=total("tracked"),
        fell=total("fell"),
        exits=total("exit"),
        distance=avg("distance"),
        y_cm=avg("y_cm"),
        yaw_deg=avg("yaw_deg"),
        speed_mae=avg("speed_mae"),
        landings=n,
        low_pct=round(100 * total("low") / n, 2) if n else None,
        coverage_pct=round(100 * total("coverage_sum") / n, 2) if n else None,
        head_rms=avg("head_rms"),
        lead_s=avg("lead_s"),
        lead_n=sum(r["lead_s"] is not None for r in rows),
        **{f"xy{k}_cm": avg(f"xy{k}_cm") for k in (8, 16, 32, 48, 64)},
    )


def main(root):
    rows = []
    for level in (0, 1, 5, 9):
        init = None
        for arm in ("D", "B", "off", "plane"):
            if not (root / f"{arm}_{level}.npz").exists():
                continue
            z = read(root, arm, level)
            flat = read(root, arm, 0) if level else z
            if init is None:
                init = z["initial"]
            np.testing.assert_array_equal(init, z["initial"])
            np.testing.assert_array_equal(init, flat["initial"])
            rows += analyze(z, flat, arm, level)
    write(root / "episodes.csv", rows)
    table = []
    for arm in ("D", "B", "off", "plane"):
        for scope in ("flat", "terrain", "moving", "mild", "turning"):
            sub = [
                r
                for r in rows
                if r["arm"] == arm and (r["level"] == 0) == (scope == "flat")
            ]
            if scope == "moving":
                sub = [r for r in sub if r["route"] != "straight"]
            if scope == "mild":
                sub = [r for r in sub if r["route"] == "s_mild"]
            if scope == "turning":
                sub = [
                    r
                    for r in sub
                    if r["route"] in ("s_mild", "s_sharp", "turns", "fast_s")
                ]
            if not sub:
                continue
            for key in ("all", *routes, *groups):
                selected = [r for r in sub if key in ("all", r["route"], r["kind"])]
                if selected:
                    table.append(
                        dict(arm=arm, scope=scope, key=key, **summary(selected))
                    )
    write(root / "summary.csv", table)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
