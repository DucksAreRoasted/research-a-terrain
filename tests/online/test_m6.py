import pytest
import torch

from research_a.online import btp_routes
from research_a.online.continuous_course import scaled_spec
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.terrain_course import stage_patch, stage_specs


def test_switch_clock():
    route = torch.zeros(4, 13)
    route[:, 4] = 0.3
    route[:, 6] = 4
    route[:, 8] = -1
    route[:, 9] = 4
    route[:, 10] = torch.tensor([torch.pi, torch.pi / 2, -torch.pi / 2, 0])
    route[:, 11] = route[:, 10] + torch.pi
    state = (torch.zeros(4, 3), torch.eye(3).expand(4, -1, -1))
    assert not btp_routes.command(state, route).any()
    start = btp_routes.command(state, route, 25)
    torch.testing.assert_close(
        start[:, :2],
        torch.tensor([[-0.3, 0], [0, 0.3], [0, -0.3], [0.3, 0]]),
        atol=1e-6,
        rtol=0,
    )
    for i in (88, 97, 100, 101, 111, 174):
        now = route.clone()
        now[:, -1] = i * 0.02
        torch.testing.assert_close(
            btp_routes.command(state, now), btp_routes.command(state, route, i)
        )
    torch.testing.assert_close(
        start, -btp_routes.command(state, route, 150), atol=1e-6, rtol=0
    )


def test_memory_clear_replay():
    d = object.__new__(GpuCourseDepth)
    d.m6 = True
    d.noise_seed = 3130
    rows = torch.arange(32)
    stamps = 425 - torch.arange(40) * 5
    stamps = stamps.expand(32, -1)
    refs = torch.ones_like(stamps)
    live = d.visible_refs(rows, 425, stamps, refs)
    assert (live == -1).any() and (live == 1).any()
    assert (live[:, 1:] <= live[:, :-1]).all()
    ticks = torch.full_like(rows, 425)
    torch.testing.assert_close(live, d.visible_refs(rows, ticks, stamps, refs))
    torch.testing.assert_close(d.camera_keys(rows, 425), d.camera_keys(rows, ticks))
    assert (d.visible_refs(rows, 426, stamps, refs) <= live).all()


def test_m6_course():
    specs = list(stage_specs("D", "train", [11], m6=True))
    assert len(specs) == 6
    for _, cfg in specs:
        assert len(stage_patch(scaled_spec(cfg, 0))[0]) == 1
        for level in (1, 12, 20):
            parts, _ = stage_patch(scaled_spec(cfg, level))
            assert len(parts) > 2
            for part in parts:
                assert part.top[:, :2].min() >= -1e-6
                assert part.top[:, :2].max() <= 8.00001
                assert part.top[:, 2].min() > part.bottom


@pytest.mark.parametrize("protected", [False, True])
def test_only_restore_full_midstride_and_keep_route_phase(protected):
    from types import SimpleNamespace

    from research_a.online.m6_starts import MidStride

    n = 128
    ids = torch.arange(n)
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        omni=ids % 2 == 0,
        steps=torch.full_like(ids, 126),
        qpos=torch.zeros(n, 36),
        qvel=torch.zeros(n, 35),
        ctrl=torch.rand(n, 29),
        route=torch.rand(n, 13),
        tile=ids.clone(),
        assignment=ids.clone(),
        origins=torch.zeros(n, 3),
        draw=[ids.clone(), ids + 1, ids.clone(), ids < 0, ids.clone()],
        spawn_xy=torch.zeros(n, 2),
        cold=SimpleNamespace(explore=ids == 1),
        rng=torch.Generator().manual_seed(111),
    )
    env.qpos[:, :2] = 3
    env.qvel[:, 0] = 0.31
    env.route[:, 9] = 1
    env.route[:, 10] = 3.0
    env.route[:, -1] = 0
    saved = env.route.clone()
    saved[:, -1] = 126 * 0.02
    pool = MidStride(env)
    pool.capture(env, torch.ones(n, 2, dtype=torch.bool), ids < 0)
    if protected:
        from research_a.online.continuous_course import expand_specs
        from research_a.online.m6_curriculum import M6Curriculum

        specs = list(expand_specs(stage_specs("D", "train", [11], m6=True)))
        env.curriculum = M6Curriculum(SimpleNamespace(specs=specs), "cpu")
        env.draw[1] = torch.where(ids < 64, 12, 16)
    env.ctrl.zero_()
    env.qvel.zero_()
    pool.restore(env, ids)
    taken = env.draw[3]
    assert 0 < pool.used == taken.sum()
    assert not taken[env.omni].any()
    if protected:
        assert not taken[64:].any()
    assert (env.qvel[taken, 0] == 0.31).all()
    assert pool.contacts[taken].all()
    state = (env.qpos[:, :3], torch.eye(3).expand(n, -1, -1))
    torch.testing.assert_close(
        btp_routes.command(state, env.route, 28)[taken],
        btp_routes.command(state, saved[env.tile], 28)[taken],
    )
