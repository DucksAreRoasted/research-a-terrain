"""Compare one-step and recursive predictions driven by the exact applied target stream."""

import argparse
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import heading, unpack
from research_a.online.actions import JointTargets
from research_a.online.continuous_course import expand_specs
from research_a.online.course_reward import TerrainReward
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.env import flat_model
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, stage_specs
from scripts.online.tri_factor import SHA, load


def describe(reward, state, contact):
    foot, rot, velocity, _, _ = reward.foot_motion(state)
    xy = foot[..., None, :2] + reward.grid @ heading(rot)[..., :2, :2].mT
    nearest = reward.sample(xy)[1]
    k = reward.grid.shape[0] // 2
    rel = (nearest - nearest[..., k : k + 1]).clamp(-1, 1)
    missing = ((rel.abs() - 0.03) / 0.01).sigmoid().mean(-1)
    speed = velocity[..., :2].norm(dim=-1)
    return torch.cat([torch.stack([contact, missing, speed], -1), foot], -1)


@torch.no_grad()
def run(path, folder, seed=1010):
    cp, _ = load(path)
    run = cp["run"]
    cfg = cp["config"]
    specs = expand_specs(
        stage_specs(
            "D",
            "train",
            run["train_rows"],
            run["variants"],
            box_layout=run["box_layout"],
        ),
        center_first=run["box_center_first"],
    )
    atlas = TerrainCourse(specs, pit_floor=True)
    assert atlas.replay_geometry() == run["replay_geometry"]
    device = torch.device("cuda:0")
    model = flat_model()
    joints = JointTargets(model, device, tgi_pose=cfg["tgi_pose"])
    geo = CourseGeometry(model, device, atlas.lookup(device))
    geo.configure_world(cfg, atlas)
    reward = TerrainReward(geo, joints, tgi=True)
    wm = new_model(device, cfg).eval()
    wm.load_state_dict(cp["model"])
    with np.load(folder / f"{seed}.npz") as z:
        if str(z["sha"]) != SHA:
            raise ValueError("Wrong checkpoint")
        data = {
            k: torch.as_tensor(z[k], device=device)
            for k in (
                "state",
                "next_state",
                "target",
                "previous",
                "next_contact",
                "missing",
                "step",
                "impulse_velocity",
            )
        }
        draws = z["draws"].reshape(-1, 3)
    # Exclude world resets in continuity checks. Later evaluation masks intervening pushes.
    same = data["step"][1:] > 0
    torch.testing.assert_close(
        data["previous"][1:][same], data["target"][:-1][same], atol=2e-6, rtol=0
    )
    clean = same & ~data["impulse_velocity"][1:].any(-1)
    torch.testing.assert_close(
        data["state"][1:][clean], data["next_state"][:-1][clean], atol=0, rtol=0
    )
    real = []
    one = []
    for i in range(0, len(data["state"]), 20):
        part = {k: v[i : i + 20].flatten(0, 1) for k, v in data.items()}
        obs = describe(reward, unpack(part["next_state"]), part["next_contact"].float())
        torch.testing.assert_close(obs[..., 1], part["missing"], atol=2e-5, rtol=0)
        nxt, pred, _ = dynamics_step(
            wm,
            geo,
            unpack(part["state"]),
            part["target"],
            part["previous"],
            with_force=True,
        )
        real.append(obs)
        one.append(describe(reward, nxt, pred[:, 70:72].sigmoid()))
    shape = (*data["state"].shape[:2], 2, 6)
    real = torch.cat(real).reshape(shape)
    one = torch.cat(one).reshape(shape)
    forecasts = []
    for batch in torch.as_tensor(draws, device=device).split(2048):
        _, t, e = batch.T
        st = unpack(data["state"][t, e])
        steps = []
        for j in range(32):
            st, pred, _ = dynamics_step(
                wm,
                geo,
                st,
                data["target"][t + j, e],
                data["previous"][t + j, e],
                with_force=True,
            )
            steps.append(describe(reward, st, pred[:, 70:72].sigmoid()))
        forecasts.append(torch.stack(steps, 1))
    recursive = torch.cat(forecasts)
    for a in (real, one, recursive):
        if not torch.isfinite(a).all():
            raise ValueError("Nonfinite prediction")
    t, e = draws[:, 1:].T
    initial = one[t, e]
    delta = (initial - recursive[:, 0]).abs()
    print("first-step max difference by channel", delta.amax((0, 1)).tolist())
    if delta[..., [0, 2, 3, 4, 5]].max() > 2e-5:
        raise ValueError("First-step state mismatch")
    if ((initial[..., 1] > 0.3) != (recursive[:, 0, :, 1] > 0.3)).any():
        raise ValueError("First-step height classification mismatch")
    np.savez(
        folder / "forced.npz",
        real=real.cpu().numpy(),
        one=one.cpu().numpy(),
        recursive=recursive.cpu().numpy(),
        draws=draws,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=1010)
    args = p.parse_args()
    run(args.checkpoint, args.folder, args.seed)
