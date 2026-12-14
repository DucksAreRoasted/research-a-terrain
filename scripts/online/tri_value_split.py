"""Recreate P1 forced targets and attribute intervention bias by contact phase."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from research_a.online.actions import JointTargets
from research_a.online.course_reward import TerrainReward
from research_a.online.dynamics import new_model
from research_a.online.env import flat_model
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, stage_specs
from scripts.online.tri_bias import replay
from scripts.online.tri_factor import load
from scripts.online.tri_value_phase import parts, realized


@torch.no_grad()
def run(path, root, out):
    cp, _ = load(path)
    cfg = cp["config"]
    model = flat_model()
    device = torch.device("cuda:0")
    wm = new_model(device, cfg).eval()
    wm.load_state_dict(cp["model"])
    joints = JointTargets(model, device, tgi_pose=cfg["tgi_pose"])
    df = pd.read_csv(out / "routes.csv")
    frames = []
    for level, g in df.groupby("row"):
        atlas = TerrainCourse(
            stage_specs("D", "validation", [level], box_layout="v2"),
            pit_floor=cfg["pit_floor"],
        )
        geo = CourseGeometry(model, device, atlas.lookup(device))
        geo.configure_world(cfg, atlas)
        reward = TerrainReward(geo, joints, tgi=True)
        reward.enable_hiking(
            model, atlas, radius=cfg["edge_radius"], weight=cfg["edge_weight"]
        )
        env = SimpleNamespace(feedback_reward=reward)
        with np.load(root / "branches" / f"row{level}_150.npz") as f:
            z = dict(f)
        keep = z["keep"]
        ticks = np.where(keep, z["ticks"], 100)
        with np.load(root / "factor" / f"row{level}.npz") as f:
            start, prev = [
                torch.as_tensor(f[k][ticks, z["lanes"]], device=device).repeat(6, 1)
                for k in ["state", "prev"]
            ]
        forced = replay(
            env,
            geo,
            wm,
            start,
            prev,
            torch.as_tensor(z["target"], device=device),
            torch.as_tensor(z["contact"], device=device),
        )
        sim = realized(z["reward"], z["failed"])
        closed = realized(z["wm_reward"], z["wm_failed"])
        fixed = realized(forced["reward"], forced["failed"])
        labels = realized(forced["corrected"], forced["failed"])
        baseline = np.flatnonzero(keep)
        choice = baseline + len(keep) * g.choice.to_numpy()
        ref = pd.read_csv(root / "branches" / f"row{level}.csv")
        a = g[["row", "kind", "trial", "tick", "bias"]].copy()
        for key, x in [
            ("policy", closed - fixed),
            ("contact", fixed - labels),
            ("rest", labels - sim),
        ]:
            delta = x[:, choice] - x[:, baseline]
            np.testing.assert_allclose(delta.sum(0), ref[key + "32"], atol=2e-5, rtol=0)
            for anchor in ["base", "air3", "winner"]:
                for k, mask in parts(delta, g[anchor].to_numpy()).items():
                    a[f"{anchor}_{k}_{key}"] = (delta * mask).sum(0)
        frames.append(a)
        print("verified", level, len(g), flush=True)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(out / "route_parts.csv", index=False, float_format="%.10g")
    records = []
    for label, g in [
        ("all", frame),
        ("hard", frame[frame.row >= 7]),
        *frame.groupby("kind"),
    ]:
        for anchor in ["base", "air3", "winner"]:
            for phase in ["before", "impact", "next5", "later", "none"]:
                values = {
                    k: g[f"{anchor}_{phase}_{k}"].mean()
                    for k in ["policy", "contact", "rest"]
                }
                records.append(
                    {
                        "group": label,
                        "anchor": anchor,
                        "phase": phase,
                        "n": len(g),
                        **values,
                        "total": sum(values.values()),
                    }
                )
    pd.DataFrame(records).to_csv(out / "split.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["path", "root", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.path, args.root, args.out)
