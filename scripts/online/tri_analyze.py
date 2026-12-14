"""Paired descriptive statistics for tri_probe. No post-failure reward or labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def first(mask):
    return np.where(mask.any(0), mask.argmax(0), -1)


def returns(reward, failed):
    if reward.shape != failed.shape or not np.isfinite(reward).all():
        raise ValueError("Bad reward trace")
    live = np.vstack(
        (np.ones_like(failed[:1]), ~np.logical_or.accumulate(failed[:-1], axis=0))
    )
    return (live * reward * (0.99 ** np.arange(len(reward)))[:, None]).sum(0)


def save(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def timing(base, z, n, case):
    def change(k, tol):
        a, b = [np.nan_to_num(data[k], nan=-1) for data in (base, z)]
        return first((abs(a - b) > tol).reshape(len(a), n, -1).any(-1))

    camera = change("depth", 0.001)
    window = change("b_scan", 0.001)
    target = change("b_target", 0.001)
    np.testing.assert_array_equal(base["state"][0], z["state"][0])
    np.testing.assert_allclose(
        base["b_scan"].reshape(-1, 51)[:, :2],
        z["b_scan"].reshape(-1, 51)[:, :2],
        atol=1e-6,
    )
    rows = []
    for i in range(n):
        # Neither physical branch may already have hit the modified geometry.
        end = min(base["first"][i], z["first"][i], len(z["failed"]) * 10)
        for a in (base, z):
            dead = np.flatnonzero(a["failed"][:, i])
            if dead.size:
                end = min(end, dead[0] * 10)
        upper = int(end // 10)
        diff = z["b_target"][:upper, i] - base["b_target"][:upper, i]
        rows.append(
            {
                "case": case,
                "trial": i,
                "depth_tick": int(camera[i] * 5 if camera[i] >= 0 else -1),
                "scan_tick": window[i],
                "target_tick": target[i],
                "limit_substep": end,
                "precontact_response": int(0 <= target[i] < upper),
                "peak_joint_rad": np.abs(diff).max(initial=0),
                "first_obstacle_substep": z["first"][i]
                if z["first"][i] < 10**6
                else -1,
            }
        )
    return rows


def unsupported(feet, contact, geometry):
    """Conservative screen for high-confidence contact far above every nearby top.

    Model bottom reference point with 15 cm horizontal and 8 cm vertical tolerances.
    Does not classify an overhanging sole as penetration.
    """
    kind, x, h, dy = geometry
    near = feet[..., 0] >= x - 0.15
    if kind == "random_boxes":
        near &= (feet[..., 0] <= x + 0.55) & (np.abs(feet[..., 1] - 4 - dy) <= 0.37)
    high = feet[..., 2] - h * near > 0.08
    mask = high & (contact > 0.90)
    return (mask[1:] & mask[:-1]).any(axis=(0, 2))


def measure(folder):
    meta = json.loads((folder / "protocol.json").read_text())
    n, start, h = meta["n"], meta["start"], meta["horizon"]
    modes = meta["modes"]
    k = modes.index("sham")
    m = (k + 1) * n
    cases, events, arms, branches = [], [], [], []
    for case, (_, edge, _, _) in meta["cases"].items():
        start = meta.get("forks", {}).get(case, meta["start"])
        s = slice(start, start + h)
        with np.load(folder / f"{case}.npz") as f:
            z = {
                key: f[key]
                for key in f.files
                if key not in ("loads", "original_action", "scan")
            }
        if case == "base":
            base = z
            np.testing.assert_allclose(z["b_target"], z["target"][:, :n], atol=1e-5)
        else:
            events.extend(timing(base, z, n, case))
        np.testing.assert_allclose(z["wm_target"][0], z["target"][start, :m], atol=2e-5)
        failed = z["failed"]
        for j, mode in enumerate(modes):
            ix = slice(j * n, (j + 1) * n)
            for i in range(n):
                col = ix.start + i
                stop = first(failed[:, col : col + 1])[0]
                stop = len(failed) if stop < 0 else int(stop)
                arms.append(
                    {
                        "case": case,
                        "trial": i,
                        "mode": mode,
                        "survived": int(stop == len(failed)),
                        "reached": int(
                            stop == len(failed) and z["pos"][-1, col, 0] >= edge + 0.5
                        ),
                        "x_end": z["pos"][min(stop, len(failed) - 1), col, 0],
                    }
                )
        phys = returns(z["reward"][s, :m], failed[s, :m]).reshape(-1, n)
        wm = returns(z["wm_reward"], z["wm_failed"]).reshape(-1, n)
        for key in ("wm_feet", "feet", "wm_contact", "target"):
            if not np.isfinite(z[key]).all():
                raise ValueError(key)
        err = np.linalg.norm(z["wm_feet"] - z["feet"][s, :m], axis=-1).mean(-1) * 1000
        air = unsupported(z["wm_feet"], z["wm_contact"], meta["cases"][case])
        obs = z["first"][:n]
        valid = ~failed[:start, :m].reshape(-1, n).any(0)
        for i in range(n):
            if not valid[i]:
                continue
            chosen = int(wm[:k, i].argmax())
            ix = i + chosen * n
            live = ~(z["wm_failed"][:, ix] | failed[s, ix]).any()
            cases.append(
                {
                    "case": case,
                    "trial": i,
                    "obstacle_in_window": int(start * 10 <= obs[i] < (start + h) * 10),
                    "bracketed": int((start + 6) * 10 <= obs[i] < (start + h - 5) * 10),
                    "initial_contact_ms": (int(obs[i]) - start * 10) * 2
                    if obs[i] < 10**6
                    else -1,
                    "choice": modes[chosen],
                    "wm_gain": wm[chosen, i] - wm[0, i],
                    "real_gain": phys[chosen, i] - phys[0, i],
                    "max_real_gain": phys[:k, i].max() - phys[0, i],
                    "sham_gain": phys[k, i] - phys[0, i],
                    "feet_mm": err[-1, ix] if live else "",
                }
            )
            for j in range(k + 1):
                ix = i + j * n
                alive = ~(z["wm_failed"][:, ix] | failed[s, ix]).any()
                branches.append(
                    {
                        "case": case,
                        "trial": i,
                        "mode": modes[j],
                        "air": int(air[ix]),
                        "model": wm[j, i],
                        "physics": phys[j, i],
                        "wm_gain": wm[j, i] - wm[0, i],
                        "real_gain": phys[j, i] - phys[0, i],
                        "wm_ends": int(z["wm_failed"][:, ix].any()),
                        "physical_ends": int(failed[s, ix].any()),
                        "wm_contact_changes": np.abs(
                            np.diff(z["wm_contact"][:, ix], axis=0)
                        ).sum(),
                        "wm_peak_foot_speed": np.linalg.norm(
                            np.diff(z["wm_feet"][:, ix], axis=0), axis=-1
                        ).max()
                        / 0.02,
                        "wm_min_height": z["wm_pos"][:, ix, 2].min(),
                        "feet_mm": err[-1, ix] if alive else "",
                    }
                )
    for key, records in zip(
        ("timing", "arms", "decisions", "branches"), (events, arms, cases, branches)
    ):
        save(folder / (key + ".csv"), records)
    return meta, events, arms, cases, branches


def report(folder):
    meta, events, arms, cases, branches = measure(folder)

    def med(data):
        return round(float(np.median(data)), 3) if len(data) else None

    print("steps by case: camera, scan, target, peak, pre-contact, contact")
    for name in meta["cases"]:
        ev = [e for e in events if e["case"] == name]
        print(
            name,
            *[
                med([r[k] for r in ev if r[k] >= 0])
                for k in ("depth_tick", "scan_tick", "target_tick", "peak_joint_rad")
            ],
            sum(r["precontact_response"] for r in ev),
            med(
                [
                    r["first_obstacle_substep"] / 10
                    for r in ev
                    if r["first_obstacle_substep"] >= 0
                ]
            ),
        )
    print("reached, survived")
    for m in meta["modes"]:
        a = [r for r in arms if r["mode"] == m]
        print(m, len(a), sum(r["reached"] for r in a), sum(r["survived"] for r in a))
    for name in [*meta["cases"], "all"]:
        a = [r for r in cases if name == "all" or r["case"] == name]
        if not a:
            continue
        chosen = [r for r in a if r["choice"] != "normal"]
        print(
            name,
            len(a),
            sum(r["obstacle_in_window"] for r in a),
            len(chosen),
            sum(r["real_gain"] > 0 for r in chosen),
            *[
                round(float(np.mean([r[k] for r in a])), 5)
                for k in ("wm_gain", "real_gain", "max_real_gain")
            ],
            "sham95",
            round(float(np.quantile([abs(r["sham_gain"]) for r in a], 0.95)), 6),
        )
    for threshold in (0, 0.005, 0.01, 0.02, 0.05):
        pos = [r for r in cases if r["wm_gain"] > threshold]
        print(
            "cut",
            threshold,
            len(pos),
            sum(r["real_gain"] > threshold for r in pos),
            sum(r["real_gain"] < -threshold for r in pos),
        )
    print(
        "control feet error",
        med(
            [
                r["feet_mm"]
                for r in branches
                if r["mode"] == "normal" and r["feet_mm"] != ""
            ]
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
