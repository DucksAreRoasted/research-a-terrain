from types import SimpleNamespace

import torch

from research_a.online.continuous_course import CURRENT, FULL, WINDOW, expand_specs
from research_a.online.m6_curriculum import M6Curriculum, ObstacleReplay
from research_a.online.replay import FRAME, HORIZON, OnlineReplay
from research_a.online.terrain_course import stage_specs


def course():
    atlas = SimpleNamespace(
        specs=list(expand_specs(stage_specs("D", "train", [11], 2, m6=True)))
    )
    return M6Curriculum(atlas, "cpu")


def test_gait_gate_and_six_independent_frontiers():
    c = course()
    rng = torch.Generator().manual_seed(12)
    assert not c.sample(4096, rng)[2].any()
    c.gait(torch.tensor([[1.0, 2.0, 0.1]]).repeat(WINDOW * 2, 1))
    assert c.unlocked
    c.current[:] = torch.tensor([0, 4, 8, 12, 18, 20])
    tile, g, l, r, _local, _epoch = c.sample(120000, rng)
    assert ((tile[:, None] == c.tiles[g, l]).any(1)).all()
    assert (l[r == CURRENT] == c.current[g[r == CURRENT]]).all()
    assert (l[r == FULL] == 20).all()
    for i, rate in enumerate([0.05, 0.05, 0.1, 0.15, 0.15, 0.15]):
        assert abs((r[g == i] == FULL).float().mean() - rate) < 0.012
    assert set(l[g == 3].tolist()) == set(range(21))
    assert not (l[g == 0] > 1).logical_and(r[g == 0] != FULL).any()
    c.flat_only = True
    assert not c.sample(4096, rng)[2].any()


def test_only_full_start_current_can_promote():
    c = course()
    c.current.fill_(12)
    c.unlocked = True
    rng = torch.Generator().manual_seed(22)
    _, g, l, r, local, epoch = c.sample(16000, rng)
    keep = (r != CURRENT) | local
    c.record(
        g[keep],
        l[keep],
        r[keep],
        local[keep],
        epoch[keep],
        torch.ones_like(local[keep]),
    )
    assert not c.count.any() and (c.current == 12).all()
    c.record(g, l, r, local, epoch, torch.ones_like(local))
    assert (c.current == 13).all()
    c.record(g, l, r, local, epoch, torch.ones_like(local))
    assert not c.count.any()


def test_replay_uses_historical_tile_and_only_eligible_starts():
    c = course()
    n = 128
    env = SimpleNamespace(curriculum=c, tile_origins=torch.zeros(c.tiles.numel(), 3))
    env.tile_origins[:, 0] = 10.0
    replay = OnlineReplay(n, "cpu", capacity=16)
    ids = torch.arange(n)
    tile = c.tiles[0, torch.where(ids < 16, 20, 3), 0]
    state = torch.zeros(n, 71)
    state[:, 0] = 13
    state[:4, 0] = 10.2
    for t in range(18):
        replay.append(
            state=state,
            next_state=state,
            episode=ids * 0,
            step=ids * 0 + t,
            fallen=ids < 0,
            timeout=ids < 0,
            frame=torch.zeros(n, FRAME),
            tile=tile,
        )
    sampler = ObstacleReplay(replay, env)
    assert sampler.in_zone(ids * 0 + 12, ids).sum() == 12
    rng = torch.Generator().manual_seed(101)
    for actor in [False, True]:
        b = sampler.sample(1024, generator=rng, starts_only=actor)
        assert len(b["env"]) == 1024
        assert b["start"].max() == 18 - (1 if actor else HORIZON)
        assert b["start"].min() >= 6
        u, s, total = sampler.counts[int(actor)]
        assert u < s <= u + 128 and total == 1024
        assert sampler.in_zone(b["start"], b["env"]).sum() == s
    assert sampler.metrics()["wm_hard_zone"]["total"] == 1024
    assert not sampler.counts.any()
    replay.data["tile"].zero_()
    assert sampler.sample(128, generator=rng)["state"].shape == (128, 9, 71)
    assert sampler.metrics()["wm_hard_zone"]["selected"] == 0
