"""Audit paired perception and foot loading using recorded physics only."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def group(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def paired(manifest, observed, flat, arms=("observed", "flattened")):
    tiles = {r["tile"]: r["geometry"] for r in manifest["tiles"]}
    if len(set(tiles.values())) != len(tiles) or len(tiles) != len(manifest["tiles"]):
        raise ValueError("Duplicate geometry or name")
    expected = {(tile, rep) for tile in tiles for rep in range(manifest["repeats"])}
    if (
        not observed["initial_sha256"]
        or observed["initial_sha256"] != flat["initial_sha256"]
    ):
        raise ValueError("Different initial states")
    tables = []
    for data, arm in zip((observed, flat), arms, strict=True):
        if (
            data["actor_key"] != manifest["actor_key"]
            or data["round"] != manifest["round"]
        ):
            raise ValueError("Different actor or iteration")
        if (
            data["flatten_heights"] != (arm == "flattened")
            or data.get("arm", arm) != arm
            or data.get("nominal", False) != (arm in ("nominal", "constant"))
            or ("arms" in manifest and ("arm" not in data or "sha256" not in data))
            or data.get("sha256", manifest["sha256"]) != manifest["sha256"]
        ):
            raise ValueError("Invalid arm")
        rows = {(r["tile"], r["repeat"]): r for r in data["rows"]}
        if set(rows) != expected or len(rows) != len(data["rows"]):
            raise ValueError("Incomplete or repeated pairs")
        tables.append(rows)
    pairs = []
    for k in sorted(expected):
        a, b = (table[k] for table in tables)
        if (
            a["kind"] != b["kind"]
            or a["seed"] != b["seed"]
            or a["seed"] != manifest["seed"]
        ):
            raise ValueError("Different terrain or evaluation seed")
        pairs.append(
            {
                "tile": k[0],
                "kind": a["kind"],
                "delta": int(a["passed"]) - int(b["passed"]),
                "progress_delta_m": a["farthest_m"] - b["farthest_m"],
            }
        )
    result = {}
    for kind, rows in {**group(pairs, "kind"), "all": pairs}.items():
        net = {
            tile: sum(x["delta"] for x in v) for tile, v in group(rows, "tile").items()
        }
        total = sum(net.values())
        result[kind] = {
            "pairs": len(rows),
            "layouts": len(net),
            arms[0] + "_only": sum(x["delta"] > 0 for x in rows),
            arms[1] + "_only": sum(x["delta"] < 0 for x in rows),
            "net_by_layout": net,
            "mean_progress_delta_m": mean(x["progress_delta_m"] for x in rows),
            "min_net_omit_one_layout": total - max(net.values()),
            "max_net_omit_one_layout": total - min(net.values()),
        }
    return result


def compare_arms(manifest, data):
    comparisons = [("observed", "flattened")]
    if "noisy" in data:
        if (
            data["noisy"].get("sensor_noise_seed") is None
            or data["observed"].get("sensor_noise_seed") is not None
        ):
            raise ValueError("Noise intervention mismatch")
        comparisons.append(("observed", "noisy"))
    if "filled" in data:
        comparisons.extend(
            [
                ("flattened", "filled"),
                ("filled", "centers_only"),
                ("centers_only", "constant"),
                ("observed", "nominal"),
                ("observed", "constant"),
            ]
        )
    return {
        a + "_vs_" + b: paired(manifest, data[a], data[b], (a, b))
        for a, b in comparisons
    }


def region(force):
    pressure = force[:3].clip(min=0)
    total = pressure.sum()
    if total < 35 or abs(force[3]) >= 0.1 * total:
        return "unresolved"
    if pressure.max() < 0.9 * total:
        return "mixed"
    return ("rear", "middle", "front")[pressure.argmax()]


def stair_contacts(rows, regional, poses):
    """Locate first wall contact. Forward kinematics only, no simulation step."""
    import mujoco as mj

    from research_a.online.env import flat_model
    from research_a.online.terrain_course import stage_patch, stage_specs
    from research_a.robots.g1 import FEET_NAMES

    specs = dict(stage_specs("D", "validation", [1, 3, 5, 7, 9]))
    model = flat_model()
    data = mj.MjData(model)
    result = []
    for i, row in enumerate(rows):
        if row["kind"] != "stairs":
            continue
        parts, _ = stage_patch(specs[row["tile"]])
        start = float(parts[0].top[:, 0].max())
        height = float(parts[2].top[:, 2].max())
        steps = int(row["steps"])
        wall = np.abs(regional[:steps, i, :, :, 3])
        hits = np.argwhere(wall > 1.0)
        info = {
            "index": i,
            "tile": row["tile"],
            "height_m": height,
            "passed": bool(row["passed"]),
            "reached": bool(row["stair_reached"]),
            "fell": bool(row["fell"]),
        }
        result.append(info)
        if not len(hits):
            continue
        t, substep, foot = map(int, hits[0])
        body = model.site(FEET_NAMES[foot]).bodyid[0]
        ids = np.flatnonzero(
            (model.geom_bodyid == body)
            & (model.geom_contype != 0)
            & (model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
        )
        if len(ids) != 7:
            raise ValueError("Unexpected foot geometry")
        # First frame after the measured contact. The contact itself may
        # precede this pose by up to one control interval (20 ms).
        data.qpos[:] = poses[t + 1, i]
        mj.mj_fwdPosition(model, data)
        axis = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
        xyz = data.geom_xpos[ids]
        radii = model.geom_size[ids, 0]
        half = model.geom_size[ids, 1]
        caps = xyz + np.where(axis[:, :1] >= 0, 1.0, -1.0) * axis * half[:, None]
        front = np.argmax(caps[:, 0] + radii)
        info.update(
            frame=t + 1,
            substep=substep,
            foot=foot,
            x_relative_first_m=float(caps[front, 0] + radii[front] - start),
            front_cap_bottom_minus_tread_m=float(
                caps[front, 2] - radii[front] - height
            ),
            seconds_to_end=(steps - t - 1) * 0.02,
        )
    return result


def feet(meta, events, archive):
    rows = meta["rows"]
    regional = archive["regional_fz"]
    error = float(np.abs(regional.sum(-1) - archive["sensor_fz"]).max())
    if not np.isfinite(error) or error > 0.01 or regional.shape[1] != len(rows):
        raise ValueError("Force sensor or episode mismatch")
    fz = regional.mean(2)
    records = []
    for e in events:
        i, frame, foot = e["index"], e["frame"], e["foot"]
        row = rows[i]
        if (
            row["tile"] != e["tile"]
            or row["seed"] != e["seed"]
            or row["kind"] != e["kind"]
            or bool(row["passed"]) != e["passed"]
            or not 1 <= frame <= e["end"] <= row["steps"]
        ):
            raise ValueError("Event mismatch")
        after = frame + 5
        records.append(
            dict(
                **e,
                onset=region(fz[frame - 1, i, foot]),
                at100=region(fz[after - 1, i, foot]) if after <= e["end"] else "ended",
            )
        )
    result = {}
    for kind, episodes in {**group(rows, "kind"), "all": rows}.items():
        ev = [x for x in records if kind == "all" or x["kind"] == kind]
        low = [x for x in ev if x["area"] < 0.75]
        toe = [x for x in ev if x["toe_edge_frames"] >= 5]

        def counts(items, key):
            return {k: len(v) for k, v in group(items, key).items()}

        def fall_episodes(items):
            return len({x["index"] for x in items if x["fall_500ms"]})

        result[kind] = {
            "episodes": len(episodes),
            "falls": sum(int(x["fell"]) for x in episodes),
            "events": len(ev),
            "low": len(low),
            "low_onset": counts(low, "onset"),
            "low_100ms": counts(low, "at100"),
            "toe_edge_events": len(toe),
            "toe_edge_episodes": len({x["index"] for x in toe}),
            "passed_with_toe_edge": len({x["index"] for x in toe if x["passed"]}),
            "falls_with_onset_in_last_500ms": fall_episodes(ev),
            "falls_with_toe_edge_onset_in_last_500ms": fall_episodes(toe),
        }
    stages = {}
    for name, test in (
        ("before_first_riser", lambda r: not r["stair_reached"]),
        (
            "reached_without_support",
            lambda r: r["stair_reached"] and not r["stair_supported_beyond"],
        ),
        ("after_support", lambda r: r["stair_supported_beyond"]),
    ):
        failed = [r for r in rows if r["kind"] == "stairs" and r["fell"] and test(r)]
        stages[name] = {
            "falls": len(failed),
            "with_horizontal_impact": sum(r["horizontal_impacts"] > 0 for r in failed),
            "by_tile": counts(failed, "tile"),
        }
    return {
        "sha256": meta["sha256"],
        "sensor_error_N": error,
        "by_kind": result,
        "stair_falls": stages,
        "stair_contacts": stair_contacts(rows, regional, archive["qpos"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--rounds", nargs="+", type=int, default=[3500, 4000, 4500, 5000])
    args = p.parse_args()

    def load(key):
        with gzip.open(args.evidence / (key + ".json.gz")) as source:
            return json.load(source)

    manifest = json.loads((args.evidence / "fresh_manifest.json").read_text())
    result = {
        "paired": paired(manifest, load("fresh_observed"), load("fresh_flattened")),
        "loads": {},
    }
    for n in args.rounds:
        meta = load(f"load_ema_{n}")
        if meta["sha256"] != load(f"load_{n}_summary")["checkpoint_sha256"]:
            raise ValueError("Mismatched checkpoint")
        with np.load(args.video / f"load_ema_{n}.2617.npz") as archive:
            result["loads"][n] = feet(meta, load(f"load_{n}_events"), archive)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
