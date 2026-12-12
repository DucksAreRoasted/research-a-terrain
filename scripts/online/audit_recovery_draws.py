"""Reconstruct Actor-start RNG draws and bound selection of recovery states in retained replay."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_recovery_steps import foot_trace
from audit_replay_gait import ordered, touchdowns
from summarize_transfer import checkpoint_sha256

from research_a.online.course_grid import TILE_PITCH
from research_a.online.env import flat_model
from research_a.online.recovery_starts import describe_transfer, is_forward_step
from research_a.online.replay import HISTORY


def ordered_field(snapshot, key):
    ticks = torch.arange(
        max(0, snapshot["count"] - snapshot["capacity"]), snapshot["count"]
    )
    slots = ticks % snapshot["capacity"]
    if not torch.equal(snapshot["generation"][slots], ticks):
        raise ValueError("Stale replay slot")
    return snapshot["data"][key][slots]


def cohorts(snapshot, bank, tiles):
    steps = ordered_field(snapshot, "step")
    episodes = ordered_field(snapshot, "episode")
    state = ordered_field(snapshot, "state")
    contacts = ordered_field(snapshot, "contact")
    pose_vel = torch.cat((bank["qpos_local"][:, 3:], bank["qvel"]), dim=1)
    lookup = {p.numpy().tobytes(): i for i, p in enumerate(pose_vel)}
    assert len(lookup) == len(pose_vel)
    _, data = ordered(snapshot)
    hits = touchdowns(data)
    separate = hits & ~hits.all(-1, keepdim=True)
    cohort = torch.full_like(steps, -1)
    origins = []
    model = flat_model(foot_sensors=True)
    tile_ids = ordered_field(snapshot, "tile")
    following = ordered_field(snapshot, "next_state")
    oldest = snapshot["count"] - len(steps)
    for start, world in (steps == 0).nonzero().tolist():
        source = lookup.get(state[start, world, 3:].numpy().tobytes())
        if source is None:
            continue
        if not torch.equal(contacts[start, world], bank["contact"][source]):
            raise ValueError("A matching reset has different foot contacts")
        mask = episodes[:, world] == episodes[start, world]
        follow = mask.nonzero().flatten()
        end = int(follow[-1])
        side = int(bank["foot"][source])
        events = (
            separate[:, world, 1 - side]
            & mask
            & ~(data["fallen"][:, world] | data["timeout"][:, world])
        )
        cohort[mask, world] = len(origins)
        absolute_tile = int(tile_ids[start, world])
        if not tiles[absolute_tile].endswith("_level00"):
            raise ValueError("A matching recovery reset lies outside level zero")
        grid = (
            np.array([*divmod(absolute_tile, math.ceil(math.sqrt(len(tiles)))), 0])
            * TILE_PITCH
        )
        geometry = []
        for last_tick in events.nonzero().flatten().tolist():
            q = torch.cat(
                (
                    state[start : start + 1, world, :36],
                    following[start : last_tick + 1, world, :36],
                )
            )
            trace = foot_trace(model, q.numpy(), 1 - side, grid)
            metrics = describe_transfer(
                data["fz"][start : last_tick + 1, world].numpy(), trace, 1 - side
            )
            geometry.append(
                dict(
                    confirmation_tick=oldest + last_tick,
                    qualified=is_forward_step(metrics),
                    **metrics,
                )
            )
        origins.append(
            {
                "geometry": geometry,
                "tick": oldest + start,
                "world": world,
                "source": source,
                "followed_steps": len(follow),
                "terminal_observed": bool(
                    data["fallen"][end, world] | data["timeout"][end, world]
                ),
                "confirmed_opposite_load_events": int(events.sum()),
            }
        )
    return cohort, origins


def known_ages(first, last, n):
    steps = torch.full((last["count"], n), -1, dtype=torch.long)
    for snap in (first, last):
        ages = ordered_field(snap, "step")
        start = snap["count"] - len(ages)
        steps[start : snap["count"]] = ages
        for w, age in enumerate(ages[0].tolist()):
            begin = max(0, start - age)
            before = torch.arange(age - (start - begin), age)
            known = steps[begin:start, w]
            assert ((known < 0) | (known == before)).all()
            known.copy_(before)
    return steps


def bounded_draws(rng, steps, oldest, capacity, n, batch):
    """Yield proposals that could have occupied a slot in the actual published batch."""
    proposals = torch.randint(
        capacity * n, (2 * batch,), generator=rng, device=rng.device
    ).cpu()
    lower = upper = 0
    for j, v in enumerate(proposals.tolist()):
        rel, w = divmod(v, n)
        t = oldest + rel
        age = int(steps[t, w])
        # Only the oldest HISTORY-1 slots need a known episode age.
        valid = rel >= HISTORY - 1 or age >= 0 and age <= rel
        maybe = valid or age < 0
        if maybe and lower < batch:
            yield j, t, w, age, valid and upper < batch
        lower += valid
        upper += maybe
    if lower < batch:
        raise ValueError("Cannot establish that enumeration fallback was unused")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "final", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    parent, final = load(args.parent), load(args.final)
    run = final["run"]
    if (
        run["checkpoint_sha256"] != checkpoint_sha256(args.parent)
        or run["start_sampling"] != "uniform"
        or not (run["async_collect"] and run["scan_source"] == "pstm")
    ):
        raise ValueError(
            "Requires a matching parent and pre-collection uniform start sampling"
        )
    summary_path = args.final.parent / "metrics.jsonl"
    log = [json.loads(line) for line in summary_path.read_text().splitlines()]
    first, last = (cp["restart"]["replay"] for cp in (parent, final))
    states = final["restart"]["recovery_starts"]["bank"]["states"]
    cohort, origins = cohorts(last, states, run["replay_geometry"]["tiles"])
    n = run["envs"]
    batch = run["actor_batch"]
    capacity = last["capacity"]
    if first["capacity"] != capacity or first["count"] < capacity:
        raise ValueError("Expected common full replay capacity")
    count = first["count"]
    oldest_final = last["count"] - capacity
    device = torch.device("cuda")
    rng = torch.Generator(device=device)
    rng.set_state(parent["restart"]["generators"]["starts"])
    steps = known_ages(first, last, n)
    results = []
    counts = Counter()
    draws = []
    for k, r in enumerate(log, 1):
        if (
            r["round"] != parent["round"] + k
            or r["actor_updates"] != parent["restart"]["actor_updates"] + k
            or r["overlapping"]
        ):
            raise ValueError("Unexpected ordering or number of Actor updates")
        oldest = count - capacity
        bounds = Counter()
        slots = []
        for j, t, w, age, mandatory in bounded_draws(
            rng, steps, oldest, capacity, n, batch
        ):
            if t >= oldest_final:
                item = int(cohort[t - oldest_final, w])
                if item >= 0 and 0 <= age < 5:
                    for key in ["early", "exact"] if age == 0 else ["early"]:
                        bounds[key + "_min"] += mandatory
                        bounds[key + "_max"] += 1
                    slots.append(
                        {
                            "source_reset": item,
                            "age": age,
                            "certain": mandatory,
                            "proposal": j,
                        }
                    )
        for key in ("early", "exact"):
            for bound in ("min", "max"):
                tag = key + "_" + bound
                counts[tag] += bounds[tag]
                counts["batches_" + tag] += int(bounds[tag] > 0)
        draws.extend(slots)
        results.append(
            {
                "round": r["round"],
                "oldest": oldest,
                "count": count,
                "cohort_draws": slots,
            }
        )
        new = r["transitions"] // n
        expected = run["steps"] or (2 + int(r["round"] % 2 == 0))
        assert new == count + expected and new * n == r["transitions"]
        count = new
    expected_rng = final["restart"]["generators"]["starts"]
    if not torch.equal(rng.get_state(), expected_rng) or count != last["count"]:
        raise ValueError("RNG endpoint or replay clock disagrees with checkpoint")
    for d in draws:
        o = origins[d["source_reset"]]
        for bound in ("min", "max"):
            if bound == "max" or d["certain"]:
                o["draws_" + bound] = o.get("draws_" + bound, 0) + 1
    summary = {
        "parent_sha256": checkpoint_sha256(args.parent),
        "final_sha256": checkpoint_sha256(args.final),
        "original_log_sha256": checkpoint_sha256(summary_path),
        "actor_rng_endpoint_verified": True,
        "rounds": len(log),
        "batch": batch,
        "total_draws": len(log) * batch,
        "retained_first_tick": oldest_final,
        "bank_resets_all_training": final["restart"]["recovery_starts"]["used"],
        "cohort_resets": len(origins),
        "cohort_bounds": dict(counts),
        "cohort_distinct_reset_bounds": [
            len({d["source_reset"] for d in draws if d["certain"]}),
            len({d["source_reset"] for d in draws}),
        ],
        "cohort_right_censored": sum(not x["terminal_observed"] for x in origins),
        "cohort_with_opposite_load_event": sum(
            x["confirmed_opposite_load_events"] > 0 for x in origins
        ),
        "origins": origins,
        "draws_by_round": results,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k not in ("origins", "draws_by_round")})


if __name__ == "__main__":
    main()
