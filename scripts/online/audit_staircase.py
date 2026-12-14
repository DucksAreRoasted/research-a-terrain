"""Repeat the locked five-step evaluations with substep contact and WM audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.low_step import RiserStepDynamics, StepActor
from research_a.online.replay import FRAME, HISTORY
from research_a.online.staircase import Staircase, StaircaseG1, StairGeometry
from research_a.robots.g1 import CONTROL_DECIMATION, SIM_DT
from scripts.online.train_staircase import observation

N = 24
SEEDS = (181, 2741)
LEFT_RIGHT = ("left", "right")
HIT_N = 25.0
LOAD_N = 35.0
FRAME_MS = SIM_DT * 1000


class TraceEnv(StaircaseG1):
    def __init__(self, terrain, config):
        super().__init__(N, terrain, config, terminate_lateral=False)
        self.substeps = []
        self.warm = wp.to_torch(self.sim.wp_data.qacc_warmstart)

    def contacts(self):
        totals, fields = super().contacts(by_level=True)
        self.substeps.append((self.state(), *fields))
        return totals

    @torch.no_grad()
    def step(self, actions):
        self.substeps.clear()
        result = super().step(actions)
        substeps = tuple(torch.stack(x) for x in zip(*self.substeps, strict=True))
        return result, substeps


@torch.no_grad()
def replay(actor, config, terrain, seed):
    """Use the original EMA evaluation loop and the original perturbations."""
    e = TraceEnv(terrain, config)
    g = StairGeometry(e.model, e.device, terrain)
    rng = torch.Generator(device=e.device).manual_seed(seed)
    e.qvel[:, :2] = 0.01 * torch.randn((N, 2), device=e.device, generator=rng)
    prev = e.joints.from_controls(e.ctrl)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    h = e.qpos.new_zeros(N, HISTORY, FRAME)
    cmd = e.qpos.new_tensor([[0.45, 0, 0]]).expand(N, -1)
    active = torch.ones(N, dtype=torch.bool, device=e.device)
    hits = torch.zeros_like(active)
    best = e.qpos[:, 0].clone()
    falls = torch.zeros_like(active)
    success = torch.zeros_like(active)
    end = torch.zeros_like(e.steps)
    raw_states = [e.state()]
    control, history, warm = [], [], []
    peak, impact_z, loads, stance = [], [], [], []
    for tick in range(e.max_steps):
        raw = e.state()
        h = torch.cat(
            (h[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        a = actor.mean(h, e.steps[:, None] >= lag, cmd, observation(g, unpack(raw)))
        history.append(h)
        warm.append(e.warm.clone())
        (next_raw, prev, fallen, done, _, events), substeps = e.step(actor.transform(a))
        control.append(prev)
        state, p, z, load, support = substeps
        raw_states.append(state)
        peak.append(p)
        impact_z.append(z)
        loads.append(load)
        stance.append(support)
        hits |= active & events[:, 0].any(1)
        best = torch.where(active, torch.maximum(best, next_raw[:, 0]), best)
        falls |= active & fallen
        success |= active & done & (next_raw[:, 0] >= terrain.finish + 0.15)
        end = torch.where(active, tick + 1, end)
        active &= ~(done | fallen)
        if not active.any():
            break
    states = torch.cat((raw_states[0][None], *raw_states[1:]))
    batch = {
        "state": states,
        "target": torch.stack(control),
        "history": torch.stack(history),
        "warm": torch.stack(warm),
        "peak": torch.cat(peak),
        "impact_z": torch.cat(impact_z),
        "top": torch.cat(loads),
        "stance": torch.cat(stance),
        "end": end,
        "success": success,
        "falls": falls,
        "best_x": best,
    }
    points = g.points(unpack(states.flatten(0, 1))).reshape(len(states), N, 2, 15, 3)
    batch["points"] = points
    summary = {
        "seed": seed,
        "episodes": N,
        "success": success.sum().item(),
        "falls": falls.sum().item(),
        "riser_hit": hits.sum().item(),
        "mean_farthest_x_m": best.mean().item(),
    }
    return {k: v.cpu().numpy() for k, v in batch.items()}, summary


def sustained(x, length=3):
    counts = np.convolve(x.astype(np.int8), np.ones(length, np.int8), "valid")
    return np.r_[counts >= length, np.zeros(length - 1, bool)]


def phase_at(support, tick):
    if support[tick]:
        gaps = np.flatnonzero(~support[:tick])
        touchdown = int(gaps[-1] + 1) if len(gaps) else 0
        initial_stance = not len(gaps)
        prior = np.flatnonzero(support[: max(touchdown - 1, 0)])
        lift = int(prior[-1] + 1) if len(prior) else 0
        at_touchdown = not initial_stance and tick - touchdown < 3
        return (
            {
                "phase": "touchdown" if at_touchdown else "stance",
                "lift_ms": None,
                "swing_ms_at_contact": None,
                "swing_fraction": None,
                "ms_since_support": int((tick - touchdown) * FRAME_MS),
            },
            lift if at_touchdown else tick,
            tick + 1,
        )
    prior = np.flatnonzero(support[:tick])
    lift = prior[-1] + 1 if len(prior) else 0
    following = np.flatnonzero(support[tick + 1 :])
    land = int(tick + 1 + following[0]) if len(following) else len(support)
    fraction = float((tick - lift) / (land - lift)) if len(following) else None
    phase = (
        "swing_censored"
        if fraction is None
        else (
            "early_swing"
            if fraction < 1 / 3
            else "mid_swing"
            if fraction < 2 / 3
            else "late_swing"
        )
    )
    return (
        {
            "phase": phase,
            "lift_ms": int(lift * FRAME_MS),
            "swing_ms_at_contact": int((tick - lift) * FRAME_MS),
            "swing_fraction": fraction,
        },
        lift,
        land,
    )


def tread_coverage(points, terrain, level):
    edge = level * terrain.tread
    far = edge + terrain.tread + (0.60 if level == terrain.count - 1 else 0.0)
    return float(
        (
            (points[:, 0] >= edge)
            & (points[:, 0] < far)
            & (np.abs(points[:, 1]) <= terrain.half_width)
        ).mean()
    )


def episode_record(trace, terrain, seed, i):
    ticks = int(trace["end"][i]) * CONTROL_DECIMATION
    states = trace["state"][: ticks + 1, i]
    floor = terrain.height(torch.from_numpy(states[:, :2])).numpy()
    bad = (states[1:, 2] - floor[1:] < 0.43) | (
        1 - 2 * np.square(states[1:, 4:6]).sum(1) < 0.65
    )
    fall_at = int(np.flatnonzero(bad)[0]) if bad.any() else None
    valid = fall_at + 1 if fall_at is not None else ticks
    p = trace["points"][: valid + 1, i]
    front = trace["peak"][:valid, i]
    top = trace["top"][:valid, i]
    load = trace["stance"][:valid, i]
    rows, feet, landings = [], [], []
    toe = p[:, :, -3:, :]
    for level in range(terrain.count):
        edge, crest = level * terrain.tread, (level + 1) * terrain.rise
        for f, foot in enumerate(LEFT_RIGHT):
            walls = np.flatnonzero(front[:, f, level] >= HIT_N)
            landing = (
                np.flatnonzero(sustained(top[:, f, level] >= LOAD_N))
                if valid >= 3
                else []
            )
            if not len(walls) and not len(landing):
                continue
            if len(landing):
                first = int(landing[0])
                landings.append(
                    {
                        "level": level + 1,
                        "foot": foot,
                        "event": "top_support",
                        "tick": first,
                        "landing_ms": int(first * FRAME_MS),
                        "landing_coverage": tread_coverage(
                            p[first + 1, f], terrain, level
                        ),
                    }
                )
            t = int(walls[0] if len(walls) else landing[0])
            support = sustained(load[:, f] >= LOAD_N)
            phase, lift, land = phase_at(support, t)
            # Use a local band around the riser during this same swing.
            points = toe[lift : min(land + 1, valid + 1), f]
            xs, ys, zs = np.moveaxis(points, -1, 0)
            band = (np.abs(xs - edge) <= 0.035) & (np.abs(ys) <= terrain.half_width)
            clear = (zs[band] - crest) * 1000
            delayed = [int(j) for j in landing if j >= t - 2]
            touch = (
                delayed[0] if delayed else (int(landing[0]) if len(landing) else None)
            )
            z = float(trace["impact_z"][t, i, f, level]) if len(walls) else None
            event = {
                "level": level + 1,
                "foot": foot,
                "event": "riser_hit" if len(walls) else "clean_landing",
                "tick": t,
                "time_ms": int(t * FRAME_MS),
                "contact_clearance_mm": (z - crest) * 1000 if z is not None else None,
                "toe_clearance_at_event_mm": float(
                    (toe[t, f, :, 2].min() - crest) * 1000
                ),
                "min_toe_clearance_near_riser_mm": float(clear.min())
                if clear.size
                else None,
                "landing_ms": int(touch * FRAME_MS) if touch is not None else None,
                # Positions at the end of the substep which carried the load.
                "landing_coverage": tread_coverage(p[touch + 1, f], terrain, level)
                if touch is not None
                else None,
                "landing_before_hit": bool(touch is not None and touch < t)
                if len(walls)
                else False,
                **(phase if len(walls) else {}),
            }
            feet.append(event)
        level_hits = [
            r for r in feet if r["level"] == level + 1 and r["event"] == "riser_hit"
        ]
        level_land = [r for r in landings if r["level"] == level + 1]
        rows.append(
            {
                "level": level + 1,
                "edge_m": edge,
                "crest_m": crest,
                "first_hit": min(level_hits, key=lambda x: x["tick"], default=None),
                "first_landing": min(
                    level_land, key=lambda x: x["landing_ms"], default=None
                ),
            }
        )
    hit = min(
        (r for r in feet if r["event"] == "riser_hit"),
        key=lambda r: r["tick"],
        default=None,
    )
    fall = None
    if fall_at is not None:
        point = states[fall_at + 1, :3]
        last = np.argwhere(front >= HIT_N)
        last = last[-1] if len(last) else None
        fall = {
            "time_ms": int(fall_at * FRAME_MS),
            "x_m": float(point[0]),
            "y_m": float(point[1]),
            "pelvis_height_m": float(point[2]),
            "level": round(float(floor[fall_at + 1]) / terrain.rise),
            "last_hit_level": int(last[2] + 1) if last is not None else None,
            "last_hit_foot": LEFT_RIGHT[last[1]] if last is not None else None,
            "since_last_hit_ms": int((fall_at - last[0]) * FRAME_MS)
            if last is not None
            else None,
        }
    end = states[valid]
    route = (states[: valid + 1, 0] >= 0.0) & (
        np.abs(states[: valid + 1, 1]) > terrain.half_width
    )
    departures = np.flatnonzero(route)
    side_exit = None
    if len(departures):
        t = int(departures[0])
        pose = states[t]
        w, x, y, z = pose[3:7]
        yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        side_exit = {
            "time_ms": int(t * FRAME_MS),
            "x_m": float(pose[0]),
            "y_m": float(pose[1]),
            "yaw_deg": float(yaw),
        }
    top_levels = [r["level"] for r in rows if r["first_landing"] is not None]
    crossed_x_only = bool(trace["success"][i])
    passed_on_treads = (
        crossed_x_only
        and abs(end[1]) <= terrain.half_width
        and terrain.count in top_levels
    )
    if fall is not None:
        fall["forward_section"] = int(
            np.clip(1 + np.floor(fall["x_m"] / terrain.tread), 0, terrain.count)
        )
        fall["outside_treads_laterally"] = abs(fall["y_m"]) > terrain.half_width
    return {
        "seed": seed,
        "episode": i,
        "success": crossed_x_only,
        "passed_on_treads": bool(passed_on_treads),
        "furthest_x_m": float(trace["best_x"][i]),
        "valid_substeps": valid,
        "first_hit": hit,
        "fall": fall,
        "levels": rows,
        "feet": feet,
        "first_side_exit": side_exit,
        "final_x_m": float(end[0]),
        "final_y_m": float(end[1]),
        "final_z_m": float(end[2]),
        "loaded_levels": top_levels,
    }


@torch.no_grad()
def audit_model(model, geo, trace, episodes, device):
    """One- and eight-step event checks on actions actually executed in MuJoCo."""
    anchors = []
    for row in episodes:
        i = row["episode"]
        for level in row["levels"]:
            event = level["first_hit"] or level["first_landing"]
            if event is None:
                continue
            t = (
                event["tick"] if level["first_hit"] else event["landing_ms"] // FRAME_MS
            ) // CONTROL_DECIMATION
            start = max(0, int(t) - 3)
            end = min(start + 8, row["valid_substeps"] // CONTROL_DECIMATION)
            if end - start != 8:
                continue
            anchors.append(
                (
                    i,
                    start,
                    level["level"] - 1,
                    LEFT_RIGHT.index(event["foot"]),
                    row["success"],
                )
            )
    ids, start, levels, feet, _success = map(np.array, zip(*anchors, strict=True))
    t = start[:, None] + np.arange(8)
    sub = t[..., None] * CONTROL_DECIMATION + np.arange(CONTROL_DECIMATION)
    real_raw = trace["state"][t * CONTROL_DECIMATION, ids[:, None]]
    next_raw = trace["state"][(t + 1) * CONTROL_DECIMATION, ids[:, None]]
    ctrl = trace["target"][t, ids[:, None]]
    prev = trace["target"][np.maximum(t - 1, 0), ids[:, None]].copy()
    prev[t == 0] = geo.default_target
    front = (
        trace["peak"][
            sub, ids[:, None, None], feet[:, None, None], levels[:, None, None]
        ].max(2)
        >= HIT_N
    )
    upper = (
        trace["top"][
            sub, ids[:, None, None], feet[:, None, None], levels[:, None, None]
        ].mean(2)
        >= LOAD_N
    )
    # The learnt event is per foot relative to the local riser. Exclude windows
    # where that foot contacted a different riser so the binary targets agree.
    all_front = (
        trace["peak"][sub, ids[:, None, None], feet[:, None, None]].max((2, 3)) >= HIT_N
    )
    all_top = (
        trace["top"][sub, ids[:, None, None], feet[:, None, None]].mean(2).max(2)
        >= LOAD_N
    )
    valid = ((front == all_front) & (upper == all_top)).all(1)
    x = torch.as_tensor(real_raw, device=device)
    u = torch.as_tensor(ctrl, device=device)
    last = torch.as_tensor(prev, device=device)
    f = torch.as_tensor(feet, device=device)
    idx = torch.arange(len(f), device=device)
    state = unpack(x[:, 0])
    forecast, teacher, forecast_foot, teacher_foot = [], [], [], []
    for j in range(8):
        state, _, _, _, logit = model.transition(state, geo, u[:, j], last[:, j])
        corrected, _, _, _, local = model.transition(
            unpack(x[:, j]), geo, u[:, j], last[:, j]
        )
        forecast.append(logit.sigmoid()[idx, :, f])
        teacher.append(local.sigmoid()[idx, :, f])
        forecast_foot.append(geo.feet(state)[0][idx, f])
        teacher_foot.append(geo.feet(corrected)[0][idx, f])
    actual_foot = geo.feet(
        unpack(torch.as_tensor(next_raw.reshape(-1, 71), device=device))
    )[0]
    actual_foot = actual_foot.reshape(len(ids), 8, 2, 3)[idx, :, f].cpu().numpy()
    outputs = {
        "teacher": torch.stack(teacher, 1).cpu().numpy(),
        "rollout": torch.stack(forecast, 1).cpu().numpy(),
        "teacher_foot": torch.stack(teacher_foot, 1).cpu().numpy(),
        "rollout_foot": torch.stack(forecast_foot, 1).cpu().numpy(),
    }
    audit = []
    for k, (run, begin, level, foot, ok) in enumerate(anchors):
        audit.append(
            {
                "seed": episodes[run]["seed"],
                "episode": run,
                "success": bool(ok),
                "level": level + 1,
                "foot": LEFT_RIGHT[foot],
                "control_start": int(begin),
                "local_riser_window": bool(valid[k]),
                "physical_front": front[k].tolist(),
                "physical_upper": upper[k].tolist(),
                "teacher_front": outputs["teacher"][k, :, 0].tolist(),
                "teacher_upper": outputs["teacher"][k, :, 1].tolist(),
                "rollout_front": outputs["rollout"][k, :, 0].tolist(),
                "rollout_upper": outputs["rollout"][k, :, 1].tolist(),
                "teacher_foot_z_error_mm": (
                    (outputs["teacher_foot"][k, :, 2] - actual_foot[k, :, 2]) * 1000
                ).tolist(),
                "rollout_foot_z_error_mm": (
                    (outputs["rollout_foot"][k, :, 2] - actual_foot[k, :, 2]) * 1000
                ).tolist(),
            }
        )
    return audit


def write_lines(path, rows):
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--from-traces", action="store_true", help="Analyze the existing raw arrays"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    torch.manual_seed(213)
    actor = StepActor(ck["config"]).cuda().eval()
    actor.load_state_dict(ck["ema"])
    wm = RiserStepDynamics().cuda().eval()
    wm.load_state_dict(ck["model"])
    terrain = Staircase()
    episodes, audit = [], []
    for seed in SEEDS:
        raw_file = args.output / f"raw_{seed}.npz"
        if args.from_traces:
            with np.load(raw_file) as stored:
                logged = {k: stored[k] for k in stored.files}
        else:
            logged, summary = replay(actor, ck["config"], terrain, seed)
            print(json.dumps(summary), flush=True)
            np.savez_compressed(raw_file, **logged)
        per_episode = [episode_record(logged, terrain, seed, i) for i in range(N)]
        episodes.extend(per_episode)
        model = StaircaseG1(1, terrain, ck["config"])
        geometry = StairGeometry(model.model, "cuda", terrain)
        geometry.default_target = model.joints.default.cpu().numpy()
        audit.extend(audit_model(wm, geometry, logged, per_episode, model.device))
    write_lines(args.output / "episodes.jsonl", episodes)
    write_lines(args.output / "world_model.jsonl", audit)


if __name__ == "__main__":
    main()
