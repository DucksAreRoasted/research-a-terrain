"""P31. Translate the first or all stone rows, holding robot initial states fixed."""

import argparse
from pathlib import Path

import mujoco_warp as mjw
import numpy as np
import pandas as pd
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.foot_loads import FootLoads
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import TerrainCourse, stage_specs
from scripts.online.tri_factor import course_environment, load
from scripts.online.tri_probe import act

SHIFTS = [-25, -20, -15, -10, 0, -5, 5, 10, 15, 20, 25]


def atlas_for(shifts, first_only):
    cfg = next(
        c for _, c in stage_specs("D", "validation", [9]) if c.kind == "stepping_stones"
    )
    atlas = TerrainCourse([(f"stone_{i}", cfg) for i in shifts], pit_floor=True)
    for cm, (parts, _) in zip(shifts, atlas.tiles, strict=True):
        assert len(parts) == 153
        for p in parts[2 : 17 if first_only else 152]:
            p.top[:, 1] = (p.top[:, 1] + cm / 100).clip(0, 8)
            if np.ptp(p.top[:, 1]) < 0.001:
                raise ValueError("Out of bounds stone")
    return atlas


class Rows(FootLoads):
    """Sum each foot's vertical force on upward-facing stone contacts by row."""

    def __init__(self, e):
        super().__init__(e)
        labels = np.full(e.model.ngeom, -1)
        for t, (parts, _) in enumerate(e.atlas.tiles):
            for i, p in enumerate(parts[2:152], 2):
                geom = e.model.geom(f"course_{t:02d}_{i:04d}")
                labels[geom.id] = (i - 2) // 15
                top = geom.pos + geom.size - e.atlas.origins[t]
                np.testing.assert_allclose(top, p.top.max(0), atol=5e-6)
        self.labels = torch.as_tensor(labels, device=e.device)
        self.force = self.output.new_zeros((e.num_envs, 10, 2, 10))

    def __call__(self, tick):
        d = self.data
        mjw.contact_force(self.env.sim.wp_model, d, self.wp_ids, True, self.wp_forces)
        geom = wp.to_torch(d.contact.geom).long().clamp(0, len(self.labels) - 1)
        body = self.geom_body[geom]
        ground = body[:, 0] == 0
        side = self.side[torch.where(ground, body[:, 1], body[:, 0])]
        row = self.labels[torch.where(ground, geom[:, 0], geom[:, 1])]
        nz = wp.to_torch(d.contact.frame).reshape(-1, 3, 3)[:, 0, 2]
        valid = (
            (self.ids < wp.to_torch(d.nacon)[0])
            & (side >= 0)
            & (row >= 0)
            & (torch.where(ground, nz, -nz) >= 0.9)
        )
        fz = torch.where(ground, self.forces[:, 2], -self.forces[:, 2])
        world = wp.to_torch(d.contact.worldid).long().clamp(0, self.env.num_envs - 1)
        tmp = self.output.new_zeros(self.env.num_envs * 20)
        tmp.scatter_add_(
            0,
            20 * world + 10 * side.clamp_min(0) + row.clamp_min(0),
            torch.where(valid, fz, 0.0),
        )
        self.force[:, tick] = tmp.view(-1, 2, 10)


@torch.no_grad()
def collect(cp, actor, source, out, first_only, repeat):
    shifts = SHIFTS[::-1] if repeat else SHIFTS
    atlas = atlas_for(shifts, first_only)
    count = 8 * len(shifts)
    e, geo, sensor = course_environment(cp, atlas, count, 2910, False)
    e.contact_observer = observer = Rows(e)
    ix = (
        pd.read_csv(source / "row9.csv")
        .query("kind=='stepping_stones' and mode=='none'")
        .sort_values("trial")
        .lane.to_numpy()
    )
    with np.load(source / "row9.npz") as z:
        start = torch.as_tensor(z["state0"][ix], device=e.device).repeat_interleave(
            len(shifts), 0
        )
    e.qpos.copy_(start[:, :36])
    e.qpos[:, :3] += e.origins - e.origins.new_tensor([10.0, 0, 0])
    e.qvel.copy_(start[:, 36:])
    hist = e.qpos.new_zeros(count, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    live = torch.ones_like(e.steps, dtype=torch.bool)
    logs = []
    for tick in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        u = act(actor, hist, e.steps[:, None] >= lag, geo.command(unpack(raw)), scan)
        nxt, _, failed, done = e.step(u)
        st = unpack(nxt)
        logs.append(
            {
                "live": live.clone(),
                "passed": e.passed,
                "failed": failed,
                "feet": geo.feet(st)[0] - e.origins[:, None],
                "body": nxt[:, :3] - e.origins,
                "force": observer.force.clone(),
                "fpm": scan.view(count, 2, 51)[:, :, :2].clone(),
            }
        )
        live &= ~(done | failed)
        if tick % 200 == 0:
            print(first_only, repeat, tick, int(live.sum()), flush=True)
        if not live.any():
            break
    data = {k: torch.stack([z[k] for z in logs]).cpu().numpy() for k in logs[0]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite result")
    tops = np.array([[p.top for p in parts[2:152]] for parts, _ in atlas.tiles])
    np.savez_compressed(
        out / f"{'first' if first_only else 'all'}_{repeat}.npz",
        shifts=shifts,
        tops=tops,
        **data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "source", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cp, actor = load(args.path)
    args.out.mkdir(parents=True, exist_ok=False)
    for only in (False, True):
        for repeat in (0, 1):
            collect(cp, actor, args.source, args.out, only, repeat)
