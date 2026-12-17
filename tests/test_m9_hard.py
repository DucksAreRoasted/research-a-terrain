from types import SimpleNamespace

import torch

from research_a.online.continuous_course import expand_specs
from research_a.online.m6_curriculum import M6Curriculum, ObstacleReplay, FULL
from research_a.online.terrain_course import TerrainCourse, stage_specs
from audit_m9_preview import flatten_far


def test_hard_geometry_and_curriculum():
    # Recorded geometry fingerprints from M8 and the original M9 run.
    for hard, expected in [
        (False, "312eb4a4f5a399124aa491713a25cc3e62c21c3f5a5acc547fcf0194f8ec8897"),
        (True, "5a5768696345608387fbbb0d2f13c1a897fff861b8f7e89df113bcdae16081d3"),
    ]:
        specs = stage_specs("D", "train", [11], box_layout="v2", hard_course=hard)
        atlas = TerrainCourse(expand_specs(specs))
        assert atlas.replay_geometry()["scene_sha256"] == expected
        assert len(atlas.tiles) == 126
    validation = TerrainCourse(stage_specs("D", "validation", [1,3,5,7,9], hard_course=True))
    assert len(validation.tiles) == 30
    assert all(c.profile == "m6" for _, c in validation.specs)
    course = M6Curriculum(atlas, "cpu")
    rng = torch.Generator().manual_seed(109)
    assert course.sample(4096, rng)[2].max() == 0
    course.unlocked = True
    course.current.fill_(12)
    tiles, group, level, role, *_ = course.sample(4096, rng)
    assert (level[role == FULL] == 20).all()
    assert (role == FULL).sum() > 400
    assert torch.equal(course.tiles[group, level, 0], tiles)
    origin = torch.as_tensor(atlas.origins)
    state = torch.zeros(1, 16, 71)
    tile = course.tiles[0, 16, 0]
    state[:, 8:, 0] = origin[tile, 0] + 2
    class Replay:
        capacity = 1
        data = {"tile": tile.expand(1, 16), "state": state}

        def sample_indices(self, n, **kw):
            return torch.zeros(n, dtype=torch.long), torch.arange(n)

        def read(self, ticks, env, **kw):
            return env

    sampler = ObstacleReplay(Replay(), SimpleNamespace(curriculum=course, tile_origins=origin))
    for actor in (True, False):
        selected = sampler.sample(8, generator=rng, starts_only=actor)
        assert selected[-1] >= 8 and torch.equal(selected[:7], torch.arange(7))
    assert sampler.metrics()["actor_hard_zone"] == dict(uniform=0, selected=1, total=8)


def test_flatten_far():
    scan = torch.randn(5, 162)
    scan[:, 132:] = torch.randint(2, (5, 30)).float()
    scan[0, 132:] = 0
    changed = flatten_far(scan)
    assert torch.equal(changed[:, :112], scan[:, :112])
    assert torch.equal(changed[:, 132:], scan[:, 132:])
    valid = scan[:, 142:162]
    assert torch.equal(changed[0], scan[0])
    torch.testing.assert_close((changed[:,112:132]*valid).sum(1), (scan[:,112:132]*valid).sum(1))
