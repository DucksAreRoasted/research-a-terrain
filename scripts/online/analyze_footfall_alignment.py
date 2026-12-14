"""Join FastD scans, landed sole centers, forces and costs from one physical replay."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from research_a.online.hiking_edges import exposed_rims
from research_a.online.terrain_course import TerrainCourse
from scripts.online.report_foot_loads import replay_specs


def adjacent_pairs(xy):
    ids = np.arange(49).reshape(7, 7)
    a = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    b = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    # Clipping the query window at the raster limits can duplicate a cell or
    # an entire pair. Count each distinct pair of positions only once.
    _, inverse = np.unique(xy, axis=0, return_inverse=True)
    valid = inverse[a] != inverse[b]
    a, b = a[valid], b[valid]
    _, keep = np.unique(
        np.sort([inverse[a], inverse[b]], axis=0).T, axis=0, return_index=True
    )
    return a[keep], b[keep]


def rim_distance(point, rims):
    if not len(rims):
        return None
    a, b = rims[:, 0, :2], rims[:, 1, :2]
    v = b - a
    t = ((point - a) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-12)
    return float(np.linalg.norm(point - (a + t.clip(0, 1)[:, None] * v), axis=-1).min())


def min_distance(points, point):
    return float(np.linalg.norm(points - point, axis=-1).min()) if len(points) else None


def scan_metrics(xy, heights, truth, landing):
    a, b = adjacent_pairs(xy)
    mid = (xy[a] + xy[b]) / 2
    seen = np.isfinite(heights)
    both = seen[a] & seen[b]
    known_truth = np.isfinite(truth[a]) & np.isfinite(truth[b])
    truth_step = known_truth & (np.abs(truth[a] - truth[b]) >= 0.06)
    seen_step = both & (np.abs(heights[a] - heights[b]) >= 0.06)
    same_step = (
        truth_step
        & seen_step
        & (np.sign(heights[a] - heights[b]) == np.sign(truth[a] - truth[b]))
    )
    near = np.linalg.norm(mid - landing, axis=-1) <= 0.10
    _, distinct = np.unique(xy, axis=0, return_index=True)
    return {
        "visible_fraction": float(seen[distinct].mean()),
        "landing_to_window_m": min_distance(xy, landing),
        "landing_to_visible_step_m": min_distance(mid[seen_step], landing),
        "landing_to_visibility_limit_m": min_distance(mid[seen[a] != seen[b]], landing),
        "nearby_true_step": bool((near & truth_step).any()),
        "nearby_same_step_visible": bool((near & same_step).any()),
        "nearby_true_pairs": int((near & truth_step).sum()),
        "nearby_true_pairs_visible": int((near & truth_step & both).sum()),
        "nearby_true_pairs_detected": int((near & same_step).sum()),
        "nearby_observed_pairs_with_truth": int((near & seen_step & known_truth).sum()),
    }


def summarize(rows):
    def median(key, subset=rows):
        values = [r[key] for r in subset if r[key] is not None]
        return float(np.median(values)) if values else None

    matched = [r for r in rows if r["matched_future_contact"]]
    return {
        "events": len(rows),
        "matched_future_contacts": len(matched),
        "median_matched_fpm_to_contact_m": median("fpm_to_contact_m", matched),
        "median_matched_fpm_to_load_m": median("fpm_to_load_m", matched),
        "median_matched_fpm_to_rim_m": median("fpm_to_rim_m", matched),
        "median_matched_load_to_rim_m": median("load_to_rim_m", matched),
        "median_load_to_rim_m": median("load_to_rim_m"),
        "within_5cm_of_sample": sum(r["landing_to_window_m"] <= 0.05 for r in rows),
        "median_visible_fraction": median("visible_fraction"),
        "nearby_true_step_events": sum(r["nearby_true_step"] for r in rows),
        "nearby_same_step_visible_events": sum(
            r["nearby_same_step_visible"] for r in rows
        ),
        "nearby_true_pairs": sum(r["nearby_true_pairs"] for r in rows),
        "nearby_true_pairs_visible": sum(r["nearby_true_pairs_visible"] for r in rows),
        "nearby_true_pairs_detected": sum(
            r["nearby_true_pairs_detected"] for r in rows
        ),
        "nearby_observed_pairs_with_truth": sum(
            r["nearby_observed_pairs_with_truth"] for r in rows
        ),
        "median_cost": {k: median(k) for k in rows[0] if k.startswith("cost_")}
        if rows
        else {},
    }


def matched_contact(contacts, query, onset):
    """Return the post-transition index of the first swing contact near load onset."""
    hits = np.flatnonzero(contacts[query : onset + 1]) + query
    if contacts[query - 1] or not len(hits):
        return None
    first = int(hits[0])
    if first < onset - 2 or not contacts[first : onset + 1].all():
        return None
    return first


def analyze(folder):
    meta = json.loads((folder / "FastD.json").read_text())
    tiles = dict(replay_specs(meta))
    events = json.loads((folder / "events.json").read_text())
    grouped = defaultdict(list)
    for event in events:
        grouped[event["seed"], event["tile"]].append(event)
    output = []
    for seed in sorted({r["seed"] for r in events}):
        with np.load(folder / f"scan.{seed}.npz") as data:
            frames = dict(data)
        for tile, cfg in tiles.items():
            rows = grouped[seed, tile]
            if not rows:
                continue
            atlas = TerrainCourse([(tile, cfg)], pit_floor=meta["config"]["pit_floor"])
            surface = atlas.lookup("cpu")
            rims = exposed_rims(atlas.tiles[0][0])
            # Query at pose frame - 10 (0.20 s before the recorded load onset).
            # Array slot t describes the scan at pose t and the landing at t+1.
            keep = [r for r in rows if r["frame"] > 10]
            if not keep:
                continue
            tick = np.array([r["frame"] - 10 for r in keep], dtype=int)
            env = np.array([r["index"] for r in keep], dtype=int)
            foot = np.array([r["foot"] for r in keep], dtype=int)
            windows = frames["query_xy"][tick, env, foot]
            heights, valid = surface.query(torch.from_numpy(windows))
            truth = heights.masked_fill(~valid, torch.nan).numpy()
            for j, (r, t, i, f) in enumerate(zip(keep, tick, env, foot, strict=True)):
                lo, hi = r["frame"] - 1, r["end"]
                landing = frames["landed"][lo, i, f]
                predicted = frames["centers"][t, i, f]
                contacts = frames["contact"][:, i, f]
                first = matched_contact(contacts, t, lo)
                row = dict(
                    **r,
                    query_frame=int(t),
                    matched_future_contact=first is not None,
                    fpm_to_rim_m=rim_distance(predicted, rims),
                    load_to_rim_m=rim_distance(landing, rims),
                    fpm_to_load_m=float(np.linalg.norm(predicted - landing)),
                    fpm_to_contact_m=(
                        float(np.linalg.norm(predicted - frames["landed"][first, i, f]))
                        if first is not None
                        else None
                    ),
                    predicted_xy=predicted.tolist(),
                    landed_xy=landing.tolist(),
                    **scan_metrics(
                        windows[j], frames["heights"][t, i, f], truth[j], landing
                    ),
                )
                costs = frames["legacy"][lo:hi, i, f]
                at_example = r["example_frame"] - 1
                for n, name in enumerate(("support", "edge", "flat")):
                    row[f"cost_{name}_onset"] = float(costs[0, n])
                    row[f"cost_{name}_stance_mean"] = float(costs[:, n].mean())
                    row[f"cost_{name}_example"] = float(
                        frames["legacy"][at_example, i, f, n]
                    )
                hiking = frames["hiking"][:, i, f]
                row.update(
                    cost_hiking_onset=float(hiking[lo]),
                    cost_hiking_stance_mean=float(hiking[lo:hi].mean()),
                    cost_hiking_example=float(hiking[at_example]),
                )
                output.append(row)
    return meta, events, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    meta, events, rows = analyze(args.folder)
    sustained = [r for r in rows if r["toe_edge_frames"] >= 5]
    safe = [r for r in rows if r["peak_depth_mm"] == 0 and r["area"] >= 0.75]
    document = (json.dumps(rows, allow_nan=False) + "\n").encode()
    (args.folder / "aligned_events.json.gz").write_bytes(
        gzip.compress(document, mtime=0)
    )
    report = {
        "checkpoint_sha256": meta["sha256"],
        "event_sha256": hashlib.sha256(document).hexdigest(),
        "episodes": len(meta["rows"]),
        "passed": sum(bool(r["passed"]) for r in meta["rows"]),
        "recorded_load_events": len(events),
        "events_with_200ms_history": len(rows),
        "query_lead_seconds": 0.20,
        "edge_height_difference_m": 0.06,
        "landing_neighborhood_m": 0.10,
        "all": summarize(rows),
        "sustained_toe_edge": summarize(sustained),
        "no_rim_and_area_at_least_75pct": summarize(safe),
        "by_kind": {
            k: summarize([r for r in rows if r["kind"] == k])
            for k in sorted({r["kind"] for r in rows})
        },
    }
    (args.folder / "alignment.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
