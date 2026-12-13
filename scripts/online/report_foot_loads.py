"""Measure regional loading in a fresh physical run. All thresholds are diagnostic."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from research_a.online.env import flat_model
from research_a.online.hiking_edges import world_points
from research_a.online.terrain_course import stage_specs
from research_a.online.transfer_holdout import blind_specs
from scripts.online.audit_hiking import Audit, state


def intervals(mask):
    edges = np.diff(np.r_[0, mask, 0].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def bearing(force):
    on = False
    active = []
    for z in force:
        on = z > 10 if on else z >= 35
        active.append(on)
    return np.array(active)


def area(a, q):
    # Area quadrature on a nominal 20 x 8 cm sole. Keep the legacy 15-point
    # proximity estimate separate. Query at onset only, in batches.
    x, y = np.meshgrid(
        (np.arange(40) + 0.5) * 0.005 - 0.1, (np.arange(16) + 0.5) * 0.005 - 0.04
    )
    local = a.local.new_tensor(np.stack([x, y, np.zeros_like(x)], -1).reshape(-1, 3))
    parts = []
    for i in range(0, len(q), 32):
        points = world_points(a.geo, state(q[i : i + 32], a.device), local)
        h, ok = a.geo.terrain.walkable(points[..., :2])
        parts.append(
            (ok & ((points[..., 2] - h).abs() <= 0.035)).float().mean(-1).cpu().numpy()
        )
    return np.concatenate(parts) if parts else np.empty((0, 2))


def events(a, q, fz, row, index, slip=None):
    tr = a.trace(q)
    parts = a.atlas.tiles[0][0]
    start, end = parts[0].top[:, 0].max(), parts[1].top[:, 0].min()
    result = []
    for foot in range(2):
        f = fz[:, foot]
        positive = f[:, :3].clip(min=0)
        total = positive.sum(1)
        front = (
            (total >= 35)
            & (positive[:, 2] >= 0.9 * total)
            & (abs(f[:, 3]) < 0.1 * total)
        )
        depth = tr["depth"][1:, foot].max(-1)
        for lo, hi in intervals(bearing(f.sum(1))):
            if lo == 0 or not start <= q[lo + 1, 0] <= end:
                continue
            # Exclude the first and last 40 ms of each measured stance.
            mid = np.zeros(len(f), bool)
            if hi - lo > 4:
                mid[lo + 2 : hi - 2] = True

            def longest(mask):
                return max(
                    intervals(mask), key=lambda ab: ab[1] - ab[0], default=(lo, lo)
                )

            u, v = longest(mid & front & (depth > 0))
            b, c = longest(mid & front)
            center = (u + v) // 2 + 1
            fell = bool(row["fell"] and len(f) - 1 - lo <= 25)
            observed = fell or len(f) - 1 - lo >= 25
            inside = np.flatnonzero(depth[lo:hi] > 0)
            slip_m = None
            if len(inside) and slip is not None:
                slip_m = float(slip[lo + inside[0] : hi, foot].sum() * 0.02)
            result.append(
                dict(
                    slip_m=slip_m,
                    seed=row["seed"],
                    index=index,
                    tile=row["tile"],
                    kind=row["kind"],
                    passed=bool(row["passed"]),
                    foot=foot,
                    frame=int(lo + 1),
                    end=int(hi),
                    truncated=bool(hi == len(f)),
                    edge_onset=bool(depth[lo] > 0),
                    toe_frames=int(c - b),
                    toe_edge_frames=int(v - u),
                    example_frame=int(center),
                    peak_depth_mm=float(1000 * depth[lo:hi].max()),
                    peak_cost=float(-tr["reward"][lo + 1 : hi + 1].min()),
                    example_cost=float(-tr["reward"][center]),
                    fall_500ms=fell if observed else None,
                )
            )
    coverage = area(a, q[[r["frame"] for r in result]])
    for r, value in zip(result, coverage, strict=True):
        r["area"] = float(value[r["foot"]])
    return result


def summary(rows):
    area = np.array([r["area"] for r in rows])
    eligible = [r for r in rows if r["fall_500ms"] is not None]
    slips = [r["slip_m"] for r in rows if r["slip_m"] is not None]
    return dict(
        slip_events=len(slips),
        mean_slip_m=float(np.mean(slips)) if slips else None,
        events=len(rows),
        mean_area=float(area.mean()) if len(area) else None,
        below_50=int((area < 0.5).sum()),
        below_75=int((area < 0.75).sum()),
        edge_onset=sum(r["edge_onset"] for r in rows),
        front_100ms=sum(r["toe_frames"] >= 5 for r in rows),
        front_edge_100ms=sum(r["toe_edge_frames"] >= 5 for r in rows),
        observed_500ms=len(eligible),
        fell_500ms=sum(r["fall_500ms"] for r in eligible),
        truncated=sum(r["truncated"] for r in rows),
    )


def replay_specs(meta):
    tiles = {r["tile"] for r in meta["rows"]}
    if meta.get("blind_set", all(k.startswith("blind_") for k in tiles)):
        return blind_specs()
    else:
        validation_rows = set()
        for tile in tiles:
            match = re.search(r"validation_r([0-9]+)_c", tile)
            if not match:
                raise ValueError(f"Unknown validation tile {tile}")
            validation_rows.add(int(match[1]))
        layout = meta.get("config", {}).get("box_layout", "v1")
        options = {"box_layout": layout} if layout != "v1" else {}
        return stage_specs(meta.get("stage"), "validation", sorted(validation_rows), **options)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("results/hiking/physical"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    meta = json.loads((args.folder / "FastD.json").read_text())
    model = flat_model()
    tiles = {r["tile"] for r in meta["rows"]}
    specs = replay_specs(meta)
    audits = {k: Audit(k, c, model, args.device) for k, c in specs if k in tiles}
    if tiles != audits.keys():
        raise ValueError(f"Geometry unavailable for {sorted(tiles-audits.keys())}")
    rows = []
    error = 0.0
    for seed in sorted({r["seed"] for r in meta["rows"]}):
        with np.load(args.folder / f"FastD.{seed}.npz") as archive:
            poses = archive["qpos"]
            regional = archive["regional_fz"]
            error = max(
                error, float(abs(regional.sum(-1) - archive["sensor_fz"]).max())
            )
            if not np.isfinite(error) or error > 0.01:
                raise ValueError(f"Net vertical sensor mismatch: {error}")
            fz = regional.mean(2)
            slip = archive["slip_mps"].mean(2) if "slip_mps" in archive else None
        for i, r in enumerate(x for x in meta["rows"] if x["seed"] == seed):
            n = int(r["steps"])
            rows.extend(
                events(
                    audits[r["tile"]],
                    poses[: n + 1, i],
                    fz[:n, i],
                    r,
                    i,
                    None if slip is None else slip[:n, i],
                )
            )
    (args.folder / "events.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
    report = dict(
        checkpoint_sha256=meta["sha256"],
        episodes=len(meta["rows"]),
        passed=sum(bool(r["passed"]) for r in meta["rows"]),
        max_sensor_error_N=error,
        definition="Obstacle span only. Load onset 35 N, release <=10 N. Area is nominal sole proximity (5 mm grid, 35 mm vertical tolerance). Front >=90% positive upward load, >=35 N, wall contribution <10%, excluding first and last 40 ms. Edge means a volume point inside a 5 cm rim. Sustained for >=100 ms. Fall window excludes censored negatives. Slip integrates upward-load-weighted tangential contact speed from first rim overlap through release or censoring.",
        pooled=summary(rows),
        by_kind={
            k: summary([r for r in rows if r["kind"] == k])
            for k in sorted({r["kind"] for r in rows})
        },
        by_outcome={
            str(k): summary([r for r in rows if r["passed"] == k])
            for k in [True, False]
        },
    )
    (args.folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
