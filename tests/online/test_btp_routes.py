import os
import subprocess
from types import SimpleNamespace

import torch

from research_a.online import btp_routes as routes


def test_replay_clock_and_partial_reset():
    q = torch.zeros(6, 36)
    e = SimpleNamespace(
        qpos=q,
        route=torch.zeros(6, routes.WIDTH),
        steps=torch.arange(6),
        rng=torch.Generator().manual_seed(11),
    )
    routes.reset(
        e, slice(None), torch.arange(6) * 3, torch.tensor([False] + [True] * 5)
    )
    route = routes.snapshot(e)
    state = q[:, :3], torch.eye(3).repeat(6, 1, 1)
    initial = routes.command(state, route)
    torch.testing.assert_close(initial[0], torch.tensor([0.45, 0.0, 0.0]))
    e.steps += 32
    later = routes.command(state, routes.snapshot(e))
    torch.testing.assert_close(later, routes.command(state, route, 32))
    assert not torch.equal(later, initial)
    keep = e.route.clone()
    routes.reset(
        e, torch.tensor([1, 3]), torch.tensor([8, 8]), torch.tensor([True, True])
    )
    torch.testing.assert_close(e.route[[0, 2, 4, 5]], keep[[0, 2, 4, 5]])
    assert not torch.equal(e.route[1], keep[1])
    torch.testing.assert_close(q[:, 3:7].norm(dim=1), torch.ones(6))


def test_route_freedom_and_correction():
    route = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.2, 0.0]]).repeat(
        5, 1
    )
    pos = torch.zeros(5, 3)
    pos[:, 1] = torch.tensor([0.0, 0.18, -0.18, 0.32, -0.32])
    state = pos, torch.eye(3).repeat(5, 1, 1), None, torch.zeros_like(pos)
    cmd = routes.command(state, route)
    assert (cmd[:3, 1] == 0).all() and cmd[3, 1] < 0 < cmd[4, 1]
    gain = routes.route_adjustment(state, state, cmd, route, 0)
    assert gain[0] == gain[1] == gain[2] and gain[3] < gain[0]
    assert (routes.route_adjustment(state, state, cmd * 0, route, 0) == 0).all()


def test_route_launcher(tmp_path):
    from scripts.online.train_terrain_wm import parse_training_args

    stub = tmp_path / "python"
    stub.write_text("""#!/bin/bash
printf '%s\\n' "$@"
""")
    stub.chmod(0o755)
    argv = subprocess.check_output(
        ["bash", "scripts/online/run_btp_routes.sh", "scratch"],
        env=dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin"),
        text=True,
    ).splitlines()[2:]
    _, a, _ = parse_training_args(argv)
    assert a.btp_routes and a.btp and a.critic_graph and a.work_weight == 0.15


def test_actuator_work_follows_mujoco_joint_order_and_limits():
    import mujoco

    from research_a.online.actions import JointTargets
    from research_a.online.env import flat_model

    m = flat_model()
    data = mujoco.MjData(m)
    joints = JointTargets(m, "cpu")
    work = routes.MechanicalWork(m, joints)
    q = joints.default[None, :]
    dq = torch.linspace(-2.0, 2.0, 29)[None, :]
    target = joints.targets(torch.linspace(-8.0, 8.0, 29)[None, :]).requires_grad_()
    data.qpos[7:] = q[0].numpy()
    data.qvel[6:] = dq[0].numpy()
    data.ctrl[:] = joints.controls(target.detach())[0].numpy()
    mujoco.mj_forward(m, data)
    torch.testing.assert_close(
        work.torque(q, dq, target)[0],
        torch.tensor(data.qfrc_actuator[6:], dtype=q.dtype),
    )
    state = None, None, q, None, None, dq
    energy = work(state, state, target)
    grad = torch.autograd.grad(energy.sum(), target)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    assert energy.item() > 0


def test_m5_maneuver_clock_rewards_and_imagination():
    from research_a.online.start_sampling import assign_imagination_command

    route = torch.tensor(
        [[0.0, 0.0, 0.1, 2.0, 0.5, 0.1, 1.0, 0.0, 0.2, 0.0, 3.0, 1.0, 3.0]]
    ).repeat(6, 1)
    route[:, 9] = torch.tensor([0, 1, 2, 2, 3, 3])
    route[[3, 5], 11] = -1
    pos = torch.zeros(6, 3)
    state = pos, torch.eye(3).repeat(6, 1, 1), None, pos
    after = pos + 0.01, *state[1:]
    for step in (0, 12, 32, 75, 114, 125):
        live = route.clone()
        live[:, -1] += 0.02 * step
        torch.testing.assert_close(
            routes.command(state, route, step), routes.command(state, live)
        )
    cmd = routes.command(state, route, 32)
    torch.testing.assert_close(
        cmd[1:],
        torch.tensor(
            [[-0.34, 0, 0], [0, 0.32, 0], [0, -0.32, 0], [0, 0, 0.72], [0, 0, -0.72]]
        ),
    )
    assert not routes.route_adjustment(state, after, cmd, route, 32)[1:].any()
    batch = {"route": route[:, None], "command": cmd[:, None]}
    assign_imagination_command(batch, torch.Generator().manual_seed(1))
    torch.testing.assert_close(batch["imagination_command"], cmd)


def test_m5_chicane():
    from research_a.online.continuous_course import scaled_spec
    from research_a.online.terrain_course import stage_patch, stage_specs

    for split, rows in [("train", [11]), ("validation", [1, 3, 5, 7, 9])]:
        for _, cfg in stage_specs("D", split, rows, box_layout="v2", m5=True):
            if cfg.kind != "random_boxes":
                continue
            parts, _ = stage_patch(scaled_spec(cfg, 10))
            assert len(parts) == 11
            last = 0
            for a, b in zip(parts[3::2], parts[4::2], strict=True):
                lo, hi = a.top[:, 1].max(), b.top[:, 1].min()
                assert abs(hi - lo - 0.64) < 1e-5
                offset = (lo + hi) / 2 - 4
                assert offset * last <= 0
                last = offset
