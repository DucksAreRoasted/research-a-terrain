"""P9: score the archived physical replay and forced 32-step predictions in the same reward units."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research_a.models.rollout import unpack
from research_a.online.actions import JointTargets
from research_a.online.continuous_course import expand_specs
from research_a.online.course_reward import TerrainReward
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.env import flat_model
from research_a.online.normalization import RunningNorm
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, stage_specs
from scripts.online.tri_phase_collect import missing
from scripts.online.tri_shadow_step import FULL

TERMS = (
    "support",
    "support_margin",
    "hiking_edge",
    "slip",
    "impact",
    "action_change",
    "speed",
    "turn",
    "gait",
    "clearance",
    "standing",
    "posture_and_other_motion",
)


def archive(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FULL:
            raise ValueError("D8500 full checkpoint required")
    cp = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    r = cp["restart"]["replay"]
    idx = r["generation"].argsort()
    torch.testing.assert_close(
        r["generation"][idx], torch.arange(r["count"] - r["capacity"], r["count"])
    )
    d = {
        k: v[idx]
        for k, v in r["data"].items()
        if k
        in (
            "state",
            "next_state",
            "step",
            "episode",
            "contact",
            "next_contact",
            "target",
            "previous",
            "foot_force",
            "command",
            "fallen",
            "timeout",
            "impulse_velocity",
            "tile",
            "policy_version",
            "explore",
            "load",
        )
    }
    same = d["episode"][1:] == d["episode"][:-1]
    assert torch.equal(same, ~(d["fallen"] | d["timeout"])[:-1])
    for a, b in [("previous", "target"), ("contact", "next_contact")]:
        assert torch.equal(d[a][1:][same], d[b][:-1][same])
    clean = same & ~d["impulse_velocity"][1:].any(-1)
    assert torch.equal(d["state"][1:][clean], d["next_state"][:-1][clean])
    return cp, d


def setup(cp):
    cfg, run = cp["config"], cp["run"]
    assert (
        cfg["edge_reward"] == "hiking"
        and not cfg["directed_reward"]
        and not cfg["rising_edge"]
    )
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
    model = flat_model()
    device = torch.device("cuda:0")
    joints = JointTargets(model, device, tgi_pose=cfg["tgi_pose"])
    geo = CourseGeometry(model, device, atlas.lookup(device))
    geo.configure_world(cfg, atlas)
    reward = TerrainReward(geo, joints, tgi=True)
    reward.enable_hiking(
        model, atlas, radius=cfg["edge_radius"], weight=cfg["edge_weight"]
    )
    reward.margin_weight = cfg["margin_weight"]
    critic = (
        nn.Sequential(
            RunningNorm(189),
            nn.Linear(189, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )
        .to(device)
        .eval()
    )
    critic.load_state_dict(cp["critic"])
    wm = new_model(device, cfg).eval()
    wm.load_state_dict(cp["model"])
    return np.array([cfg.kind for _, cfg in atlas.specs]), geo, reward, critic, wm


def describe(reward, critic, st, cmd, contact, target, prev, force, age):
    terms = {}
    score, h = reward.score(
        st, cmd, contact, target, prev, force, terms=terms, prior_age=age
    )
    value = critic(reward.critic_features(st, contact, cmd)).squeeze(-1)
    alive = 1 - reward.termination(st, soft=True)
    return torch.stack(
        [
            score,
            value,
            alive,
            *contact.unbind(1),
            *h.unbind(1),
            *[terms[k] for k in TERMS],
        ],
        1,
    )


def trace(d, t, e, geo, reward, critic, wm, horizon, forced):
    cmd = d["command"][t, e]
    start = d["contact"][t, e]
    real_age = start.int() * 8
    model_age = real_age
    state = unpack(d["state"][t, e])
    rows = []
    for j in range(horizon):
        i = t + j
        target = d["target"][i, e]
        prev = d["previous"][i, e]
        st = unpack(d["next_state"][i, e])
        p = d["next_contact"][i, e].float()
        args = (p, target, prev, d["foot_force"][i, e], real_age)
        real = describe(reward, critic, st, cmd, *args)
        recorded = describe(reward, critic, st, d["command"][i, e], *args)
        real_age = torch.where(p >= 0.5, real_age + 1, 0)
        parts = [real, recorded]
        if forced:
            state, pred, force = dynamics_step(
                wm, geo, state, target, prev, with_force=True
            )
            prob = pred[:, 70:72].sigmoid()
            parts.append(
                describe(
                    reward, critic, state, cmd, prob, target, prev, force, model_age
                )
            )
            model_age = torch.where(prob >= 0.5, model_age + 1, 0)
        rows.append(torch.stack(parts, 1))
    x = torch.stack(rows, 1)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite rollout")
    torch.testing.assert_close(x[..., 0], x[..., 7:].sum(-1), atol=2e-6, rtol=1e-5)
    return x.cpu().numpy()


@torch.no_grad()
def run(path, out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cp, d = archive(path)
    families, geo, reward, critic, wm = setup(cp)
    out.mkdir(parents=True, exist_ok=False)
    d = {k: v.cuda() for k, v in d.items()}
    h = torch.cat(
        [missing(geo, reward, x) for x in d["next_state"].flatten(0, 1).split(4096)]
    ).reshape_as(d["contact"])
    if not torch.isfinite(h).all():
        raise ValueError("Invalid foot geometry")
    extra = {
        k: d[k].cpu().numpy()
        for k in (
            "tile",
            "episode",
            "step",
            "fallen",
            "timeout",
            "contact",
            "next_contact",
            "command",
            "explore",
            "policy_version",
        )
    }
    np.savez_compressed(
        out / "archive.npz",
        **extra,
        missing=h.cpu().numpy(),
        push=d["impulse_velocity"].any(-1).cpu().numpy(),
        families=families,
        terms=TERMS,
        first=cp["restart"]["replay"]["count"] - len(h),
    )
    onset = ~d["contact"] & d["next_contact"]
    risk = (onset & (h > 0.3)).any(-1)
    print("risk", risk.sum().item(), "onset", onset.sum().item(), flush=True)
    rng = np.random.default_rng(9182)
    # Draw uniformly without peeking at later rewards or contact. Select before censoring.
    ticks, worlds = risk.shape
    flat = rng.choice((ticks - 31) * worlds, 65536, replace=False)
    ids = np.column_stack(np.unravel_index(flat, (ticks - 31, worlds)))
    for label, points, horizon, forced in [
        ("uniform", ids, 32, True),
        ("event", matched(d, onset, h, risk), 70, False),
    ]:
        np.save(out / f"{label}.npy", points)
        for j, batch in enumerate(torch.as_tensor(points, device="cuda").split(2048)):
            t, e = batch[:, :2].T
            x = trace(d, t, e, geo, reward, critic, wm, horizon, forced)
            np.save(out / f"{label}_{j}.npy", x)
            print(label, j, x.shape, flush=True)


def matched(d, onset, h, risk):
    # Controls are ordinary same-foot contacts, matched before inspecting any later rewards.
    from scipy.spatial import cKDTree

    n = len(h) - 69

    def array(x):
        return x[:n].cpu().numpy()

    touch = array(onset)
    hazard = array(h) > 0.3
    tile = array(d["tile"])
    cmd = array(d["command"])
    step = array(d["step"])
    rows = []
    for k in np.unique(tile):
        for f in range(2):
            a = touch[..., f] & (tile == k)
            case = np.argwhere(a & hazard[..., f])
            if not len(case):
                continue
            control = np.argwhere(a & ~array(risk))

            def features(x):
                i, j = x.T
                return np.column_stack([step[i, j] / 100, cmd[i, j] / 0.1, i / 100])

            if len(control):
                _, idx = cKDTree(features(control)).query(features(case))
            for j, (t, e) in enumerate(case):
                pair = len(rows)
                rows.append((t, e, f, pair, 1))
                if len(control):
                    rows.append((*control[idx[j]], f, pair, 0))
    return np.asarray(rows, dtype=np.int64)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.path, args.out)
