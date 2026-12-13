"""One-step derivative probe at synthetic poses around a development gap."""

import argparse
import json
from pathlib import Path
import torch
from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.low_step import StepActor
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    TerrainG1,
    stage_specs,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    cp = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    cfg = cp["config"]
    atlas = TerrainCourse(
        [x for x in stage_specs("D", "validation", [9]) if x[1].kind == "gaps"]
    )
    n = 128
    e = TerrainG1(n, cfg, atlas, max_steps=250)
    geo = CourseGeometry(e.model, e.device, e.surface)
    geo.configure_world(cfg, atlas)
    reward = e.feedback_reward
    actor = StepActor(cfg).cuda()
    actor.load_state_dict(cp["actor"])
    model = new_model(e.device, cfg)
    model.load_state_dict(cp["model"])
    model.requires_grad_(False)
    sensor = GpuCourseDepth(
        atlas,
        n,
        e.device,
        replay_capacity=0,
        query_layout="tgi",
        fpm_online=True,
        fpm_weights=cp["fpm"],
        command=geo.command,
        forward_stride=2,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(cp["fpm_round"] > cp["run"]["fpm_bootstrap"])
    raw = e.state()
    rim = float(atlas.tiles[0][0][2].top[:, 0].max())
    raw[:, 0] = rim + torch.linspace(-0.25, 0.12, n, device=e.device)
    raw[:, 36] = 0.45
    state = unpack(raw)
    prev = e.joints.from_controls(e.ctrl)
    cmd = geo.command(state)
    scan = sensor.observe(raw, e.steps, e.episode, 0)
    history = proprioception(raw, e.joints.default, prev)[:, None].expand(-1, 5, -1)
    mask = torch.ones(n, 5, dtype=torch.bool, device=e.device)
    target = e.joints.targets(
        actor.transform(actor.mean(history, mask, cmd, scan)).clamp(-10, 10)
    )
    nxt, pred, forces = dynamics_step(model, geo, state, target, prev, with_force=True)
    terms = {}
    total, _ = reward.score(
        nxt, cmd, pred[:, 70:72].sigmoid(), target, prev, forces, terms=terms
    )
    torch.testing.assert_close(sum(terms.values()), total, atol=1e-5, rtol=1e-5)
    center, rot, v, w, _ = reward.foot_motion(nxt)
    offset = reward.volume @ rot.mT
    depth = reward.rims.depth(center.unsqueeze(-2) + offset)
    speed = (v.unsqueeze(-2) + torch.linalg.cross(w.unsqueeze(-2), offset)).norm(dim=-1)
    scale = -0.02 * reward.edge_weight / n
    position = scale * (depth * (speed.detach() + 0.001)).sum()
    velocity = scale * (depth.detach() * (speed + 0.001)).sum()

    def grad(x):
        values = torch.autograd.grad(
            x, tuple(actor.parameters()), retain_graph=True, allow_unused=True
        )
        return torch.cat([g.flatten() for g in values if g is not None])

    a, b, c = map(grad, (position, velocity, terms["hiking_edge"].mean()))
    torch.testing.assert_close(a + b, c, rtol=1e-4, atol=1e-6)
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in (a, b, c))
    print(
        json.dumps(
            dict(
                synthetic_poses=n,
                rim_m=rim,
                penetrating=int((depth > 0).any((1, 2)).sum()),
                actor_gradient_norm=dict(
                    position=float(a.norm()),
                    velocity=float(b.norm()),
                    combined=float(c.norm()),
                ),
                mean_terms={k: float(v.detach().mean()) for k, v in terms.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
