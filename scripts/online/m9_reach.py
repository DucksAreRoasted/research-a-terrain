"""Replay physical states on identical camera frames. No policy update."""

import sys
from pathlib import Path

import pandas as pd
import torch
from evaluate_pstm_holdout import (
    CourseGeometry,
    StepActor,
    TerrainCourse,
    TerrainG1,
    holdout_sensor,
    proprioception,
    stage_specs,
    unpack,
)

from research_a.online.gpu_course_depth import DEPTH_AGE, expmap, mv
from research_a.online.m9 import LAYOUTS, preview_grid


@torch.no_grad()
def main():
    cp = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
    dest = Path(sys.argv[2])
    raw, prev, ct, cmd, _, live, *extra = torch.load(
        dest / "data.pt", map_location="cuda:0", weights_only=True
    )
    cfg = cp["config"]
    atlas = TerrainCourse(
        stage_specs(
            "D",
            "validation",
            [1, 3, 5, 7, 9],
            box_layout=cfg["box_layout"],
            hard_course=cfg["hard_course"],
        ),
        pit_floor=cfg["pit_floor"],
    )
    n = raw.shape[1]
    e = TerrainG1(n, cfg, atlas, max_steps=1050, seed=111)
    g = CourseGeometry(e.model, e.device, e.surface)
    a = StepActor(cfg).cuda().eval()
    a.load_state_dict(cp["ema"])
    s = holdout_sensor(cp, e, g)
    grids = {key: preview_grid(e.device, key) for key in LAYOUTS}
    if sys.argv[3:] not in ([], ["32"], ["48"]):
        raise SystemExit("Expected checkpoint, directory and optionally 32 or 48")
    baseline, candidate, horizon = (
        ("reach32", "stride48", 48)
        if sys.argv[3:] == ["48"]
        else ("legacy", "reach32", 32)
    )
    layouts = (baseline, candidate)
    prefix = "stride" if horizon == 48 else "reach"
    foot = torch.stack([g.feet(unpack(x))[0] for x in raw])
    stable = len(extra) == 3
    if stable:
        loads = extra[1]
        off, on = loads < 15, loads > 35
        prefix += "_stable"
    else:
        # Explicit legacy fallback for archived trajectories without average Fz.
        print("Legacy contact flag only. Recollect to measure stable support.")
        off, on = ~ct, ct
    hit = off[:-4] & off[1:-3] & on[2:-2] & on[3:-1] & on[4:]
    logs = []
    speeds = []
    for t in range(len(raw) - horizon - 2):
        step = torch.full_like(e.steps, t)
        old = {}
        s.preview_layout = baseline
        s.preview = grids[baseline]
        x = s.observe(raw[t], step, e.episode, t, details=old, command=cmd[t])
        if t < 100:
            continue
        recent = s.sequence[:, None] - s.lag
        refs = (s.rows[:, None] * s.capacity + recent % s.capacity).int()
        refs = refs.masked_fill((recent < 0) | (s.slot_ticks[refs] < t - DEPTH_AGE), -1)
        state = unpack(raw[t])
        new = {}
        s.preview_layout = candidate
        s.preview = grids[candidate]
        y = s.query(state, refs, cmd[t], details=new)
        torch.testing.assert_close(x[:, :102], y[:, :102], atol=0, rtol=0)
        if t == 220:
            ids = torch.arange(2048, device=e.device) % n
            args = (tuple(q[ids] for q in state), refs[ids], cmd[t, ids])
            for rep in range(12):
                for key in layouts if rep % 2 == 0 else layouts[::-1]:
                    s.preview_layout = key
                    s.preview = grids[key]
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record()
                    for _ in range(20):
                        s.query(*args)
                    end.record()
                    end.synchronize()
                    if rep >= 2:
                        speeds.append(
                            {"layout": key, "ms": start.elapsed_time(end) / 20}
                        )
        obs = proprioception(raw[t], e.joints.default, prev[t])[:, None]
        mask = torch.ones(n, 1, dtype=torch.bool, device=e.device)

        def action(scan, obs=obs, mask=mask, t=t):
            return a.transform(a.mean(obs, mask, cmd[t], scan)).clamp(-10, 10)

        delta = (action(y) - action(x)).abs().mean(-1)
        dt, row, side = (
            hit[t - 1 : t + horizon - 1] & live[t + 3 : t + horizon + 3, :, None]
        ).nonzero(as_tuple=True)
        target = foot[t + dt + 1, row, side, :2]

        if stable:
            truth, surface = e.surface.walkable(target)
            row, dt, target, truth = (
                row[surface],
                dt[surface],
                target[surface],
                truth[surface],
            )
            waist = expmap(state[2][:, 12:15, None] * s.waist_axes)
            torso = state[0] + mv(state[1] @ waist[:, 0], s.waist_offset)

        def dist(xy, visible, height, row=row, target=target):
            known = visible[row]
            if stable:
                known = known & ((height[row] - truth[:, None]).abs() <= 0.03)
            return (
                (xy[row] - target[:, None])
                .norm(dim=-1)
                .masked_fill(~known, 10.0)
                .amin(1)
            )

        fpm = dist(old["xy"], old["z"].isfinite(), old["z"])
        stats = [row, dt + 1, delta[row], fpm]
        for scan, info in [(x, old), (y, new)]:
            valid = scan[:, 132:162].bool()
            height = torso[:, 2:3] - 0.5 - scan[:, 102:132] if stable else None
            stats.extend(
                [dist(info["preview_xy"], valid, height), valid[row].float().mean(-1)]
            )
            near = (
                torch.cdist(
                    info["preview_xy"],
                    old["xy"],
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                .masked_fill(~old["z"][:, None, :].isfinite(), 10.0)
                .amin(2)
            )
            stats.extend(
                [
                    ((near <= r) & valid).float().mean(1)[row]
                    for r in (0.035, 0.05, 0.075)
                ]
            )
        logs.append(torch.stack(stats, 1))
    table = pd.DataFrame(
        torch.cat(logs).cpu().numpy(),
        columns=[
            "world",
            "delay",
            "action_change",
            "fpm",
            baseline,
            "old_vis",
            "old35",
            "old50",
            "old75",
            candidate,
            "new_vis",
            "new35",
            "new50",
            "new75",
        ],
    )
    kinds = [cfg.kind for _, cfg in atlas.specs]
    table["kind"] = [kinds[int(i) % len(kinds)] for i in table.world]
    for key in layouts:
        for radius in (0.035, 0.05, 0.10):
            table[f"{key}_union_{round(radius * 1000)}mm"] = (table[key] <= radius) | (
                table.fpm <= radius
            )
        table[key + "_hit"] = table[key] <= 0.10
        table[key + "_union"] = table[key + "_hit"] | (table.fpm <= 0.10)
    table.to_csv(dest / f"{prefix}_events.csv", index=False)
    print(len(table), table.mean(numeric_only=True))
    print(table.groupby("kind").mean(numeric_only=True).round(4).to_string())
    pd.DataFrame(speeds).to_csv(dest / f"{prefix}_speed.csv", index=False)
    print(pd.DataFrame(speeds).groupby("layout").median())


if __name__ == "__main__":
    main()
