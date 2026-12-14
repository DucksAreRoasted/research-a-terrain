"""Bound the supply of distinct early recovery starts at the original Actor update times."""

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from audit_recovery_draws import bounded_draws, known_ages
from summarize_transfer import checkpoint_sha256

from research_a.models.rollout import unpack
from research_a.online.continuous_course import expand_specs
from research_a.online.course_depth import DEPTH_AGE, EXPOSURE_STEPS
from research_a.online.course_restart import restore_camera
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.replay import HISTORY, OnlineReplay
from research_a.online.terrain_course import TerrainCourse, stage_specs

PREFIX = 5
QUOTA = 16


def source_roster(final, draws, log):
    """Each ordinal has known source and announcement round, even after its slot expires."""
    state = final["restart"]
    replay = state["replay"]
    bank = state["recovery_starts"]["bank"]["states"]
    n = len(bank["world"])
    order = torch.randperm(
        n, generator=torch.Generator().manual_seed(final["run"]["seed"])
    ).tolist()
    rows = []
    by_round_source = {}
    first_count = draws["draws_by_round"][0]["count"]
    last_count = first_count
    for update, entry in zip(draws["draws_by_round"], log, strict=True):
        end = entry["transitions"] // final["run"]["envs"]
        if update["round"] != entry["round"] or update["count"] != last_count:
            raise ValueError("Actor sampling must precede publication for this run")
        for ordinal in range(len(rows), entry["recovery_resets"]):
            source = order[ordinal % n]
            idx = (entry["round"], source)
            if idx in by_round_source:
                raise ValueError("Ambiguous order within this collection")
            row = {
                "ordinal": ordinal,
                "source": source,
                "round": entry["round"],
                "first_tick": last_count + 1,
                "last_tick": end,
            }
            rows.append(row)
            by_round_source[idx] = row
        last_count = end
    if last_count != replay["count"] or len(rows) != state["recovery_starts"]["used"]:
        raise ValueError("Reset count or replay clock mismatch")
    round_at = {
        tick: r["round"]
        for r in rows
        for tick in range(r["first_tick"], r["last_tick"] + 1)
    }
    # Recompute rotation on the original training device. XY is chosen on placement.
    rotations = unpack(bank["qpos_local"].cuda())[1].cpu()
    fingerprint = {r.numpy().tobytes(): i for i, r in enumerate(rotations)}
    if len(fingerprint) != n:
        raise ValueError("Recovery bank rotations are not unique")
    cam = state["camera"]
    frames = cam["archive"]
    archive_size = replay["capacity"] + DEPTH_AGE + 1
    frames_by_world = defaultdict(list)
    latest = {}
    sightings = {}
    next_episode_tick = {}
    for i, (world, tick, episode) in enumerate(
        zip(
            cam["rows"].tolist(),
            frames["ticks"].tolist(),
            frames["episodes"].tolist(),
            strict=True,
        )
    ):
        cell = (world, tick % archive_size)
        if cell in latest or tick % archive_size != int(cam["cols"][i]):
            raise ValueError("Camera archive cell mismatch")
        frames_by_world[world].append((tick, episode))
        latest[cell] = tick
        key = world, episode
        sightings[key] = max(sightings.get(key, tick), tick)
        next_episode_tick[key] = min(next_episode_tick.get(key, tick), tick)
        if tick <= first_count:
            continue
        source = fingerprint.get(frames["rotation_at"][i].numpy().tobytes())
        if (
            source is None
            or frames["position_at"][i, 2] != bank["qpos_local"][source, 2]
        ):
            continue
        row = by_round_source[round_at[tick], source]
        if "tick" in row:
            raise ValueError(
                "A source signature matched multiple frames for the same reset"
            )
        row.update(tick=tick, world=world, episode=episode, evidence="exposure")
    stored = {(r["tick"], r["world"]): r for r in draws["origins"]}
    oldest = replay["count"] - replay["capacity"]
    for r in rows:
        if r.get("tick", -1) >= oldest:
            exact = stored.pop((r["tick"], r["world"]))
            if exact["source"] != r["source"]:
                raise ValueError("Camera and physical reset disagree")
            r.update(
                evidence="exposure_and_physics",
                min_age_count=min(PREFIX, exact["followed_steps"]),
                max_age_count=min(PREFIX, exact["followed_steps"]),
            )
    if stored:
        raise ValueError("The exposure audit missed a physically verified reset")

    # A reset on the last collection step has no published step-zero transition yet.
    env = state["env"]
    poses = torch.cat((bank["qpos_local"][:, 3:], bank["qvel"]), dim=1)
    lookup = {x.numpy().tobytes(): i for i, x in enumerate(poses)}
    for w in (env["steps"] == 0).nonzero().flatten().tolist():
        pose = torch.cat((env["qpos"][w, 3:], env["qvel"][w]))
        source = lookup.get(pose.numpy().tobytes())
        if source is None:
            continue
        r = by_round_source[round_at[last_count], source]
        if "tick" in r or not torch.equal(
            state["collector"]["active"][w], bank["contact"][source]
        ):
            raise ValueError("Inconsistent unpublished reset")
        r.update(
            tick=last_count,
            world=w,
            episode=int(env["episode"][w]),
            evidence="unpublished",
            min_age_count=0,
            max_age_count=0,
        )
    for r in rows:
        if "tick" not in r:
            r.update(evidence="log_only", min_age_count=1, max_age_count=PREFIX)
            # Any already published reset in the retained interval was physically matched.
            r["last_tick"] = min(r["last_tick"], oldest - 1)
            if r["first_tick"] > r["last_tick"]:
                raise ValueError("Unresolved ordinal inside fully verified replay")
            continue
        tick = r["tick"]
        r["first_tick"] = r["last_tick"] = tick
        if r["evidence"] == "unpublished":
            continue
        w, e = r["world"], r["episode"]
        lower = 1
        upper = min(PREFIX, last_count - tick)
        # In the first five steps, an additional exposure can only be a new reset.
        # A newer occupant of the same ring cell may have hidden such an exposure.
        for age in range(1, upper):
            t = tick + age
            if next_episode_tick.get((w, e + 1), last_count) <= t:
                upper = age
                break
            if sightings[w, e] >= t or (
                lower == age and latest.get((w, t % archive_size), -1) < t
            ):
                lower = age + 1
        if r["evidence"] == "exposure_and_physics":
            if not lower <= r["min_age_count"] <= upper:
                raise ValueError("Camera lifetime bounds exclude the measured episode")
        else:
            r.update(min_age_count=lower, max_age_count=upper)
    known = [(r["tick"], r["world"]) for r in rows if "tick" in r]
    if known != sorted(set(known)):
        raise ValueError("Confirmed reset order disagrees with seeded bank order")
    for frames in frames_by_world.values():
        frames.sort()
    # If the exposure was lost, bound its location using the camera write clock and
    # the monotone episode IDs on either side. Enforce the bank's reset order below.
    options = []
    for r in rows:
        if "tick" in r:
            options.append([(r["tick"], r["world"])])
            continue
        candidates = []
        for t in range(r["first_tick"], r["last_tick"] + 1):
            for w, frames in frames_by_world.items():
                if latest.get((w, t % archive_size), -1) <= t:
                    continue
                j = bisect_left(frames, (t, -1))
                if 0 < j < len(frames):
                    next_t, next_e = frames[j]
                    gap = next_e - frames[j - 1][1]
                    if gap == 0 or (gap == 1 and (next_t - t) % EXPOSURE_STEPS):
                        continue
                candidates.append((t, w))
        options.append(sorted(candidates))
    # A strictly increasing sequence exists; keep every position consistent with
    # an earlier and a later sequence, without assuming which missing world reset.
    previous = (-1, -1)
    for i, candidates in enumerate(options):
        options[i] = [x for x in candidates if x > previous]
        if not options[i]:
            raise ValueError("No ordered placement for a recorded reset")
        previous = options[i][0]
    following = (last_count + 1, 0)
    for r, candidates in zip(reversed(rows), reversed(options), strict=True):
        candidates = [x for x in candidates if x < following]
        if not candidates:
            raise ValueError("No ordered placement for a recorded reset")
        following = candidates[-1]
        r["first_tick"], r["last_tick"] = candidates[0][0], candidates[-1][0]
        if "tick" not in r:
            r["possible_origins"] = candidates
    return rows


def pool(rows, oldest, count):
    low, high = set(), set()
    lower_slots = upper_slots = 0
    for row in rows:
        a, b = row["first_tick"], row["last_tick"]
        # For ages 0..4 the five-frame history requires the original step zero.
        if b < oldest or a >= count or not row["max_age_count"]:
            continue
        upper_slots += min(row["max_age_count"], count - max(oldest, a))
        high.add(row["source"])
        if a >= oldest and b < count:
            lower_slots += min(row["min_age_count"], count - b)
            low.add(row["source"])
    return {
        "transition_bounds": [lower_slots, upper_slots],
        "source_bounds": [len(low), len(high)],
    }


def original_hits(final, parent, rows, updates):
    """Conservative bounds on actual targeted-prefix hits under the original uniform draws."""
    first, last = (cp["restart"]["replay"] for cp in (parent, final))
    n, batch = (final["run"][k] for k in ("envs", "actor_batch"))
    ages = known_ages(first, last, n)
    starts = defaultdict(list)
    hits = []
    for i, r in enumerate(rows):
        options = r.get("possible_origins") or [(r["tick"], r["world"])]
        hits.append({tuple(pos): [0, 0] for pos in options})
        for origin, w in options:
            for a in range(r["max_age_count"]):
                t = origin + a
                age = int(ages[t, w])
                if age >= 0 and a != age:
                    continue
                starts[t, w].append((i, origin, a < r["min_age_count"]))
    rng = torch.Generator(device="cuda")
    rng.set_state(parent["restart"]["generators"]["starts"])
    for r in updates:
        low = high = 0
        for _, t, w, _, certain in bounded_draws(
            rng, ages, r["oldest"], last["capacity"], n, batch
        ):
            matches = [
                (ordinal, origin, age_certain)
                for ordinal, origin, age_certain in starts.get((t, w), [])
                if origin >= r["oldest"]
            ]
            high += bool(matches)
            low += certain and any(
                len(hits[i]) == 1 and age_certain for i, _, age_certain in matches
            )
            for i, origin, age_certain in matches:
                value = hits[i][origin, w]
                value[0] += certain and age_certain
                value[1] += 1
        r["actual_uniform_hits_bounds"] = [low, high]
    if not torch.equal(rng.get_state(), final["restart"]["generators"]["starts"]):
        raise ValueError(
            "Original Actor sampling generator did not reach the saved state"
        )

    # One ordinal occupies exactly one (tick, world), in strictly increasing
    # order. Sum scores along feasible paths, not across mutually exclusive worlds.
    ways = {(-1, -1): (0, 0)}
    for placements in hits:
        following = {}
        for pos, (low, high) in placements.items():
            earlier = [bounds for prior, bounds in ways.items() if prior < pos]
            if earlier:
                following[pos] = (
                    low + min(v[0] for v in earlier),
                    high + max(v[1] for v in earlier),
                )
        ways = following
    return [min(v[0] for v in ways.values()), max(v[1] for v in ways.values())]


@torch.no_grad()
def camera_prefixes(final, replay, batch, all_recovery):
    run, cfg = final["run"], final["config"]
    atlas = TerrainCourse(
        expand_specs(
            stage_specs(
                run["transfer_stage"], "train", run["train_rows"], run["variants"],
                box_layout=run.get("box_layout", "v1"),
            ),
            center_first=run.get("box_center_first", False),
        ),
        pit_floor=run["pit_floor"],
    )
    if atlas.replay_geometry() != run["replay_geometry"]:
        raise ValueError("Different course geometry from the saved camera")
    device = torch.device("cuda")
    sensor = GpuCourseDepth(
        atlas,
        run["envs"],
        device,
        replay_capacity=replay.capacity,
        actor_batch=run["actor_batch"],
        horizon=run["actor_horizon"],
        cache_frames=run["depth_cache_frames"],
        query_layout=run["query_layout"],
        fpm_weights=final["fpm"],
        fpm_online=run["fpm_online"],
        query_block=run["fpm_query_block"],
        forward_stride=cfg.get("forward_stride", 1),
        representation=run["representation"],
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(final["fpm_round"] > run["fpm_bootstrap"])
    restore_camera(sensor, final["restart"]["camera"])
    view = SimpleNamespace(
        capacity=replay.capacity,
        data={k: replay.data[k].to(device) for k in ("step", "episode")},
    )
    out = {}
    for label, records in (("mixed_batch", batch), ("all_recovery", all_recovery)):
        exposures, valid = [], []
        for i in range(0, len(records["start"]), run["actor_batch"]):
            b = {
                k: t[i : i + run["actor_batch"]].to(device) for k, t in records.items()
            }
            prefix = sensor.branch(view, b, pending_steps=3)
            info = {}
            features = prefix(
                unpack(b["state"][:, 0]), b["command"][:, 0], details=info
            )
            if not features.isfinite().all():
                raise ValueError("Nonfinite camera input")
            stamps = info["stamps"]
            ages = view.data["step"][b["start"] % replay.capacity, b["env"]]
            if label == "all_recovery":
                torch.testing.assert_close((stamps >= 0).sum(1), torch.ones_like(ages))
                torch.testing.assert_close(stamps.max(1).values, b["start"] - ages)
            exposures.extend((stamps >= 0).sum(1).tolist())
            valid.extend(info["z"].isfinite().sum(1).tolist())
        out[label] = {"retained_exposures": exposures, "visible_cells_of_98": valid}
    return out


def sample_snapshot(final, rows, seed):
    saved = final["restart"]["replay"]
    replay = OnlineReplay(final["run"]["envs"], "cpu", capacity=saved["capacity"])
    replay.count, replay.data, replay.generation = (
        saved["count"],
        saved["data"],
        saved["generation"],
    )
    retained = {
        r["source"]: []
        for r in rows
        if replay.oldest <= r.get("tick", -1) < replay.count
    }
    for r in rows:
        if replay.oldest <= r.get("tick", -1) < replay.count:
            for age in range(r["min_age_count"]):
                retained[r["source"]].append((r["tick"] + age, r["world"]))
    pairs = [p for group in retained.values() for p in group]
    tick, env = torch.tensor(pairs).T
    batch = replay.read(tick, env, starts_only=True)
    age = replay.data["step"][tick % replay.capacity, env]
    torch.testing.assert_close(batch["history_mask"].sum(1), age + 1)
    expected = pool(rows, replay.oldest, replay.count)
    if expected != {
        "transition_bounds": [len(pairs)] * 2,
        "source_bounds": [len(retained)] * 2,
    }:
        raise ValueError("Bounds disagree with end-of-run replay")
    rng = torch.Generator().manual_seed(seed)
    labels = sorted(retained)
    slots = torch.randperm(len(labels), generator=rng)[:QUOTA]
    sources = [labels[i] for i in slots]
    chosen = [
        retained[s][torch.randint(len(retained[s]), (), generator=rng)] for s in sources
    ]
    # A diagnostic batch only. Sampling the ordinary part may draw further early states.
    ordinary = replay.sample_indices(
        final["run"]["actor_batch"] - len(chosen), generator=rng, starts_only=True
    )
    targeted = torch.tensor(chosen).T
    tick, env = [torch.cat((u, v)) for u, v in zip(ordinary, targeted, strict=True)]
    all_starts = replay.read(tick, env, starts_only=True)
    pair_set = set(pairs)
    total_early = sum(
        p in pair_set for p in zip(tick.tolist(), env.tolist(), strict=True)
    )
    if len(tick) != final["run"]["actor_batch"] or len(set(sources)) != len(chosen):
        raise ValueError("Invalid stratified dry-run batch")
    return {
        **expected,
        "dry_run_seed": seed,
        "ordinary_slots": len(ordinary[0]),
        "targeted_slots": len(chosen),
        "targeted_distinct_sources": len(set(sources)),
        "total_early_slots": total_early,
        "targeted_source_ids": sources,
        "pstm": camera_prefixes(final, replay, all_starts, batch),
        "batch_ticks": all_starts["start"].tolist(),
        "batch_worlds": all_starts["env"].tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "final", "log", "draws", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    draws = json.loads(args.draws.read_text())
    if (checkpoint_sha256(args.final), checkpoint_sha256(args.log)) != (
        draws["final_sha256"],
        draws["original_log_sha256"],
    ):
        raise ValueError("Checkpoint or original training log mismatch")
    final = torch.load(args.final, weights_only=True, mmap=True, map_location="cpu")
    if checkpoint_sha256(args.parent) != draws["parent_sha256"]:
        raise ValueError("Parent checkpoint differs from the original RNG audit")
    parent = torch.load(args.parent, weights_only=True, mmap=True, map_location="cpu")
    log = [json.loads(s) for s in args.log.read_text().splitlines()]
    if (
        EXPOSURE_STEPS < PREFIX
        or HISTORY < PREFIX
        or len(log) != len(draws["draws_by_round"])
    ):
        raise ValueError(
            "This analysis requires the five-step prefix and original update schedule"
        )
    rows = source_roster(final, draws, log)
    by_round = [
        {
            "round": r["round"],
            "oldest": r["oldest"],
            **pool(rows, r["oldest"], r["count"]),
        }
        for r in draws["draws_by_round"]
    ]
    hit_bounds = original_hits(final, parent, rows, by_round)
    totals = {}
    for name in ("transition_bounds", "source_bounds"):
        totals[name] = {
            "first_possible_full_quota": next(
                r["round"] for r in by_round if r[name][1] >= QUOTA
            ),
            "first_guaranteed_full_quota": next(
                r["round"] for r in by_round if r[name][0] >= QUOTA
            ),
            "guaranteed_full_quota_updates": sum(r[name][0] >= QUOTA for r in by_round),
            "guaranteed_shortage_updates": sum(r[name][1] < QUOTA for r in by_round),
            "total_targeted_slots_bounds": [
                sum(min(QUOTA, r[name][i]) for r in by_round) for i in (0, 1)
            ],
        }
    out = {
        "checkpoint_sha256": draws["final_sha256"],
        "metrics_sha256": draws["original_log_sha256"],
        "original_draw_audit_sha256": checkpoint_sha256(args.draws),
        "prefix": PREFIX,
        "quota": QUOTA,
        "supply": totals,
        "original_early_draws_bounds": hit_bounds,
        "snapshot": sample_snapshot(final, rows, 4221),
        "ordinals": rows,
        "updates": by_round,
    }
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
