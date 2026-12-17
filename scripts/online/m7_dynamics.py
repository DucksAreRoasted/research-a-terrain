"""True-action forecast from established support, plus COM momentum diagnostics."""

import mujoco as mj
import numpy as np
import pandas as pd
import torch
from m7_continuity import (
    OUT,
    WEIGHTS,
    CourseGeometry,
    TerrainCourse,
    stage_specs,
    unpack,
)

from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.env import flat_model


@torch.no_grad()
def main():
    a = pd.read_csv(OUT / "anchors.csv")
    b = pd.read_csv(OUT / "episodes.csv")
    a = a.merge(b[["step", "row", "lane", "n", "result"]], on=["step", "row", "lane"])
    m = flat_model()
    d = mj.MjData(m)
    records = []
    focused = []
    for (step, row), r in a.groupby(["step", "row"]):
        r = r.query("left_ticks>0").copy()
        cp = torch.load(
            WEIGHTS / f"weights_{step}.pt", map_location="cpu", weights_only=True
        )
        cfg = cp["config"]
        atlas = TerrainCourse(
            stage_specs("D", "validation", [row], m6=True), pit_floor=True
        )
        geo = CourseGeometry(m, "cuda", atlas.lookup("cuda"))
        geo.configure_world(cfg, atlas)
        wm = new_model("cuda", cfg)
        wm.load_state_dict(cp["model"])
        wm.eval()
        z = np.load(OUT / f"{step}_{row}.npz")
        u, j, f = r.u.values, r.lane.values, r.f.values
        org = z["origins"][j]
        q = z["raw"][u + 1, j]
        foot = z["foot"][u, j, f]
        com = []
        for x in q:
            d.qpos[:] = x[:36]
            d.qvel[:] = x[36:]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_comVel(m, d)
            mj.mj_subtreeVel(m, d)
            com.append(np.r_[d.subtree_com[1], d.subtree_linvel[1]])
        com = np.array(com)
        rel = com[:, :3] - org - foot
        xi = rel[:, :2] + com[:, 3:5] * np.sqrt(np.maximum(0.2, rel[:, 2:3]) / 9.81)
        r["com_x"], r["com_y"], r["com_z"] = rel.T
        r["vx"], r["vy"], r["vz"] = com[:, 3:].T
        r["xi_x"], r["xi_y"] = xi.T
        r["xi_dist"] = np.linalg.norm(xi, axis=1)
        r["across"] = xi[:, 1] * (2 * f - 1)
        r["coverage"] = z["sole"][u, j, f]
        r["support"] = z["load"][u, j, f]
        r["pitch_sin"] = 2 * (q[:, 3] * q[:, 5] - q[:, 6] * q[:, 4])
        r["pitch_rate"] = q[:, 40]
        st = unpack(torch.as_tensor(q, device="cuda"))
        targets = z["target"]
        prev = torch.as_tensor(targets[u, j], device="cuda")
        feet = z["foot"]
        loads = z["load"]
        for h in range(1, 33):
            ix = np.minimum(u + h, r.n.values - 1)
            target = torch.as_tensor(targets[ix, j], device="cuda")
            st, _, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
            prev = target
            if h not in [1, 8, 16, 32]:
                continue
            mask = r.left_ticks >= h
            pred = geo.points(st).mean(-2).cpu().numpy() - org[:, None]
            fl = force[:, :, 2].cpu().numpy()
            r[f"feet{h}"] = np.where(
                mask, np.linalg.norm(pred - feet[ix, j], axis=2).mean(1), np.nan
            )
            r[f"load{h}"] = np.where(
                mask, ((loads[ix, j] >= 100) == (fl >= 100)).mean(1), np.nan
            )
            r[f"force{h}"] = np.where(mask, abs(fl - loads[ix, j]).mean(1), np.nan)
        # Same start as the no-pulse forks, replay physically executed joint targets.
        focus = (
            pd.read_csv(OUT / "paired.csv")
            .query(
                "p==0 and trial==0 and mode=='current' and step==@step and row==@row"
            )
            .copy()
        )
        if len(focus):
            b = focus["at"].values
            j = focus.lane.values
            st = unpack(torch.as_tensor(z["raw"][b, j], device="cuda"))
            prev = torch.as_tensor(z["prev"][b, j], device="cuda")
            for h in range(1, 33):
                ix = np.minimum(b + h - 1, targets.shape[0] - 1)
                target = torch.as_tensor(targets[ix, j], device="cuda")
                st, _, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
                prev = target
                if h not in (8, 16, 32):
                    continue
                mask = (focus.remaining >= h) & (focus.mjEnd >= h) & (focus.wmEnd >= h)
                pred = geo.points(st).mean(-2).cpu().numpy() - z["origins"][j, None]
                focus[f"fixed{h}"] = np.where(
                    mask, np.linalg.norm(pred - feet[ix, j], axis=2).mean(1), np.nan
                )
                focus[f"fixedLoad{h}"] = np.where(
                    mask,
                    (
                        (force[:, :, 2].cpu().numpy() >= 100) == (loads[ix, j] >= 100)
                    ).mean(1),
                    np.nan,
                )
            focused.append(focus)
        records.append(r)
    pd.concat(focused).to_csv(OUT / "matched.csv", index=False)
    df = pd.concat(records)
    df.to_csv(OUT / "dynamics.csv", index=False)
    print(df.filter(regex="feet|load|force").mean())
    print(df.groupby("C3")[["coverage", "xi_dist", "vx", "vy", "com_z"]].mean())


if __name__ == "__main__":
    main()
