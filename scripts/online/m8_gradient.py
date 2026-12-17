"""Check the auxiliary gradient through the actual frozen world model on a fixed scan."""

import sys
from pathlib import Path

import torch
from evaluate_btp import load_policy
from m711_bank import env, frame, routes, unpack

from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.m8 import Viability, joint_input, push


def run(cp, init):
    _, _, e, geo, s = env(("unseen", 0.96, 7261))
    actor, body = load_policy(cp, "cuda")
    s.predictor.load_state_dict(cp["fpm"])
    s.btp.load_state_dict(body.state_dict())
    wm = new_model(e.device, cp["config"]).eval().requires_grad_(False)
    wm.load_state_dict(cp["model"])
    score = Viability().cuda().eval().requires_grad_(False)
    score.load_state_dict(init["viability"])
    h = e.qpos.new_zeros(144, 5, 10)
    with torch.no_grad():
        for t in range(105):
            state = unpack(e.state())
            route = routes.snapshot(e)
            cmd = routes.command(state, route)
            scan = s.observe(e.state(), e.steps, e.episode, t, command=cmd)
            old = e.joints.from_controls(e.ctrl)
            obs = frame(state, e.joints.default, old)
            h = push(h, state[5], e.loads.mean(1) if t else h.new_zeros(144, 2))
            if t < 104:
                act = actor.transform(actor.mean(obs[:, None], None, cmd, scan, h))
                e.step(act.clamp(-10, 10))
    scan = scan.detach()
    for i in range(8):
        cmd = routes.command(state, route, i).detach()
        obs = frame(state, e.joints.default, old)
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan, h))
        if i == 0:
            first = act
        target = e.joints.targets(act.clamp(-10, 10))
        state, _, force = dynamics_step(wm, geo, state, target, old, with_force=True)
        h = push(h, state[5], force[..., 2])
        old = target
    cmd = routes.command(state, route, 8).detach()
    obs = frame(state, e.joints.default, old)
    base = actor.encode(obs[:, None], None, cmd, scan[:, :200])
    p = score(joint_input(base, scan[:, 200:], h)).sigmoid()
    loss = 0.05 * ((1 - p) * (cmd[:, 0] > 0.2)).mean()
    grads = torch.autograd.grad(
        loss, [first, actor.net[0].weight, actor.btp_head[0].weight]
    )
    norms = torch.stack([v.norm() for v in (*grads, grads[2][:, -50:])])
    print("action, trunk, joint head, history columns", norms.tolist())
    assert (norms > 0).all() and torch.isfinite(norms).all()
    assert all(v.grad is None for m in (score, wm) for v in m.parameters())


if __name__ == "__main__":
    run(
        *(
            torch.load(Path(name), map_location="cpu", weights_only=True)
            for name in sys.argv[1:]
        )
    )
