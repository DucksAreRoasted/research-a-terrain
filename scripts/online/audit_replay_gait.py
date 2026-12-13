"""Count sustained, alternating support in ordered physical B replay snapshots."""

import argparse
import json
from pathlib import Path

import torch
from fit_gait_replay import WindowPool

from research_a.robots.g1 import CONTROL_DT


def ordered(snapshot):
    data = snapshot["data"]
    count = snapshot["count"]
    ticks = torch.arange(max(0, count - snapshot["capacity"]), count)
    slots = ticks % snapshot["capacity"]
    if not torch.equal(ticks, snapshot["generation"][slots]):
        raise ValueError("Replay slot generation does not match the requested tick")
    fields = {k: data[k][slots] for k in ("episode", "step", "fallen", "timeout")}
    fields.update(
        x=data["state"][slots, :, 0],
        end_x=data["next_state"][slots, :, 0],
        vx=data["next_state"][slots, :, 36],
        command=data["command"][slots, :, 0],
        fz=data["foot_force"][slots, ..., 2],
    )
    return ticks, fields


def touchdowns(data, *, release=10.0, consecutive=2):
    """Confirm a release with opposite-foot support, then reloading in the same episode."""
    force = data["fz"]
    peak = force >= 35
    if consecutive not in (1, 2) or not 0 < release <= 35:
        raise ValueError("Invalid diagnostic threshold")
    off = (force < release if release == 35 else force <= release) & peak.flip([-1])
    armed = torch.zeros_like(off[0])
    hits = torch.zeros_like(off)
    if consecutive == 1:
        armed |= off[0]
    for i in range(1, len(off)):
        continuous = (data["episode"][i] == data["episode"][i - 1]) & (
            data["step"][i] == data["step"][i - 1] + 1
        )
        continuous &= ~(data["fallen"][i - 1] | data["timeout"][i - 1])
        if consecutive == 2:
            armed = (armed | (off[i - 1] & off[i])) & continuous[:, None]
            hits[i] = armed & peak[i - 1] & peak[i]
        else:
            armed &= continuous[:, None]
            hits[i] = armed & peak[i]
            armed |= off[i]
        armed &= ~hits[i]
    return hits


def window_sum(values, length):
    prefixes = torch.cat((torch.zeros_like(values[:1]), values.cumsum(0)), 0)
    return prefixes[length:] - prefixes[:-length]


def masks(data, hits, length):
    n = len(hits) - length + 1
    terminal = data["fallen"] | data["timeout"]
    valid = (
        (data["episode"][:n] == data["episode"][length - 1 :])
        & (data["step"][:n] + length - 1 == data["step"][length - 1 :])
        & (window_sum(terminal, length) == 0)
    )
    # Require distinct onset confirmations. Two feet landing together is not a transfer.
    separate = hits & ~hits.all(-1, keepdim=True)
    counts = window_sum(separate, length)
    advance = data["end_x"][length - 1 :] - data["x"][:n]
    tracking = (
        window_sum((data["vx"] - data["command"]).abs().double(), length) / length
    )
    return valid, counts, advance, tracking


def report(snapshot, lengths=(32, 50, 100)):
    ticks, data = ordered(snapshot)
    hits = touchdowns(data)
    stats = {}
    for length in lengths:
        valid, counts, advance, tracking = masks(data, hits, length)
        both = (counts > 0).all(-1)
        forward = advance >= 0.30 * length * CONTROL_DT
        tracked = tracking <= 0.20
        successful = valid & both & forward & tracked
        episodes = data["episode"][: len(valid)]
        starts, worlds = torch.where(successful)
        unique = torch.stack((worlds, episodes[starts, worlds]), 1).unique(dim=0)
        stats[length] = {
            "valid": int(valid.sum()),
            "one_or_more_landings": int((valid & counts.any(-1)).sum()),
            "both_feet": int((valid & both).sum()),
            "sufficient_advance": int((valid & forward).sum()),
            "both_and_advance": int((valid & both & forward).sum()),
            "both_advance_and_tracking": len(starts),
            "unique_episode_world_pairs": len(unique),
            "unique_worlds": worlds.unique().numel(),
            "max_forward_with_both_m": float(advance[valid & both].max())
            if (valid & both).any()
            else None,
            "max_forward_without_fall_m": float(advance[valid].max())
            if valid.any()
            else None,
        }
    return {
        "first_tick": int(ticks[0]),
        "last_tick": int(ticks[-1]),
        "environments": hits.shape[1],
        "confirmed_landings": hits.sum((0, 1)).tolist(),
        "horizons": stats,
        "one_tick_at_10N": touchdowns(data, consecutive=1).sum((0, 1)).tolist(),
        "one_tick_below_35N": touchdowns(data, release=35.0, consecutive=1)
        .sum((0, 1))
        .tolist(),
    }


def fall_followup(checkpoint):
    """Trace the exact early single-support windows used by the archived refit."""
    snap = checkpoint["restart"]["replay"]
    data = snap["data"]
    pools = WindowPool(checkpoint, True)
    result = {}
    for split, pairs in pools.pools.items():
        start, env = pairs.T
        episodes = data["episode"][start % snap["capacity"], env]
        stats = {}
        for h in (8, 16, 32, 50, 100):
            ticks = start[:, None] + torch.arange(h)
            slots = ticks % snap["capacity"]
            rows = env[:, None]
            known = (snap["generation"][slots] == ticks) & (
                data["episode"][slots, rows] == episodes[:, None]
            )
            fell = (known & data["fallen"][slots, rows]).any(1)
            timeout = (known & data["timeout"][slots, rows]).any(1)
            still_alive = known.all(1) & ~fell & ~timeout
            observed = fell | timeout | still_alive
            ids = torch.stack((env[fell], episodes[fell]), 1).unique(dim=0)
            stats[h] = {
                "windows": len(start),
                "fell": int(fell.sum()),
                "fell_unique_episodes": len(ids),
                "timeout": int(timeout.sum()),
                "still_alive": int(still_alive.sum()),
                "right_censored": int((~observed).sum()),
            }
        result[split] = stats
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = {}
    for path in sorted(
        args.directory.glob("models_*.pt"), key=lambda x: int(x.stem.split("_")[-1])
    ):
        cp = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        results[cp["round"]] = report(cp["restart"]["replay"])
        if cp["round"] == 500:
            results[cp["round"]]["refit_window_followup"] = fall_followup(cp)
        print(cp["round"], results[cp["round"]]["horizons"], flush=True)
    if not results:
        raise ValueError("No numbered checkpoints")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
