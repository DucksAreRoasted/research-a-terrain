"""Exercise one frozen checkpoint on live routes without optimizer updates."""

import argparse
import json
from types import SimpleNamespace

import torch
import train_terrain_wm as t
from evaluate_btp import load_policy

from research_a.online import btp_routes as routes
from research_a.online.continuous_course import expand_specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights")
    a = p.parse_args()
    cp = torch.load(a.weights, weights_only=True, map_location="cpu")
    cfg = dict(cp["config"], btp_routes=True)
    torch.manual_seed(111)
    actor, body = load_policy(cp, "cuda")
    atlas = t.TerrainCourse(
        expand_specs(t.stage_specs(None, "train", [11], box_layout="v2")),
        pit_floor=cfg["pit_floor"],
    )
    e = t.TerrainG1(32, cfg, atlas, max_steps=1050, seed=111, training=True)
    e.curriculum.current.fill_(8)
    e.curriculum.unlocked = True
    e.reset()
    geo = t.CourseGeometry(e.model, e.device, e.surface)
    geo.configure_world(cfg, atlas)
    geo.reward = e.feedback_reward
    geo.reward.margin_weight = 2.0
    geo.reward.touchdown_delay = 5
    geo.work = routes.MechanicalWork(e.model, e.joints)
    geo.work_weight = 0.15
    meter = routes.WorkMeter(e)
    e.contact_observer = meter
    depth = t.GpuCourseDepth(
        atlas,
        32,
        e.device,
        actor_batch=32,
        cache_frames=24,
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        command=geo.command,
        fpm_online=True,
        forward_stride=2,
        mark_unknown=True,
        btp=body,
    )
    depth.fpm_active.fill_(True)
    col = t.Collector(e, actor, course=geo, depth=depth)
    wm = t.new_model(e.device, cfg)
    wm.load_state_dict(cp["model"])
    opts = SimpleNamespace(**cp["run"])
    opts.actor_backend = "eager"
    policy = t.Imagination(actor, wm, geo, e.joints, opts)
    policy.critic.load_state_dict(cp["critic"])
    measured = []
    with torch.no_grad():
        for _ in range(96):
            meter.last.copy_(e.qvel[:, 6:])
            col.collect(1, update_norm=False)
            measured.append(meter.joules.clone())
        r = col.replay
        xt = lambda k: r.data[k][: r.count].flatten(0, 1)
        initial = t.unpack(xt("state"))
        torch.testing.assert_close(routes.command(initial, xt("route")), xt("command"))
        real = t.unpack(xt("next_state"))
        target = xt("target")
        pred = t.dynamics_step(
            wm, geo, initial, target, xt("previous"), with_force=True
        )[0]
        exact = torch.stack(measured).flatten()
        assert exact.isfinite().all() and exact.mean() > 0
        report = {"ticks": len(exact), "mean_measured_j": exact.mean().item()}
        for name, nxt in [("sim_endpoints", real), ("model_endpoints", pred)]:
            estimate = geo.work(initial, nxt, target)
            report[name] = {
                "mean_j": estimate.mean().item(),
                "relative_mae": ((estimate - exact).abs().mean() / exact.mean()).item(),
                "corr": torch.corrcoef(torch.stack((estimate, exact)))[0, 1].item(),
            }
        print(json.dumps(report, allow_nan=False), flush=True)
        batch = r.sample(
            32,
            generator=torch.Generator(device=e.device).manual_seed(111),
            starts_only=True,
        )
        batch["imagination_command"] = batch["command"][:, 0].clone()
        batch["imagination_command"][:3] = 0
        branch = depth.branch(r, batch)
    wm.requires_grad_(False)
    policy.critic.requires_grad_(False)
    graph = t.CourseActorGraph(batch, branch, 32, e.device)
    for i in range(4):
        if graph.graph is None:
            actor.zero_grad(set_to_none=True)
        depth_branch = depth.branch(r, batch)
        outputs = graph.run(policy, batch, depth_branch)
        assert outputs[0].isfinite()
        grad = actor.btp_head[-1].weight.grad
        assert grad is not None and grad.isfinite().all() and grad.norm() > 0
        print(
            json.dumps(
                {"step": i, "loss": outputs[0].item(), "gradient": grad.norm().item()}
            ),
            flush=True,
        )
        del outputs, grad
    assert graph.graph is not None
    print("32-step graph replay OK", flush=True)
    results = t.evaluate(
        actor,
        cfg,
        [5],
        1050,
        111,
        repeats=1,
        actor_observation="pstm",
        pstm_backend="gpu",
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        fpm_active=True,
        btp=body,
    )
    assert all(
        x["mechanical_work_j"] > 0 and (x["cot"] is not None) == x["passed"]
        for x in results
    )
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
