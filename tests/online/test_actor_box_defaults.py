"""Training defaults, checkpoint compatibility and placement along the G1 route."""

import numpy as np
import pytest
import torch

from research_a.online.continuous_course import expand_specs, scaled_spec
from research_a.online.terrain_course import stage_patch, stage_specs
from scripts.online.train_terrain_wm import parse_training_args
from scripts.online.validate_tgi_cold import layouts


def test_cold_defaults_and_overrides():
    for flag in ("--tgi-cold", "--from-scratch"):
        _, args, _ = parse_training_args([flag, "out"])
        assert (args.actor_compiler, args.box_layout) == ("inductor", "v2")
        _, args, _ = parse_training_args(
            [flag, "out", "--actor-compiler", "eager", "--box-layout", "v1"]
        )
        assert (args.actor_compiler, args.box_layout) == ("eager", "v1")


def test_resume_keeps_geometry_but_allows_compiler_override(monkeypatch):
    state = dict(round=5000, restart=True, config=dict(continuous_course=True, tgi_cold=True),
                 run=dict(from_scratch=True, tgi_cold=True, actor_compiler="eager",
                          actor_backend="cuda-graph", box_layout="v1"))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: state)
    cmd = ["--resume", "model.pt", "out"]
    _, args, _ = parse_training_args(cmd)
    assert (args.actor_compiler, args.box_layout) == ("eager", "v1")
    _, args, _ = parse_training_args(cmd + ["--actor-compiler", "inductor"])
    assert (args.actor_backend, args.actor_compiler, args.box_layout) == ("cuda-graph", "inductor", "v1")
    with pytest.raises(SystemExit):
        parse_training_args(cmd + ["--box-layout", "v2"])


def crossings(parts, y):
    return sorted(b.top[:, 0].min() for b in parts[3:] if b.top[:, 1].min() <= y <= b.top[:, 1].max())


def test_old_v2_replay_uses_the_original_seeded_subset():
    specs = [(n, c) for n, c in stage_specs("D", "train", [11], box_layout="v2")
             if c.kind == "random_boxes"]
    cfg = specs[0][1]
    full = stage_patch(cfg)[0][3:]
    order = np.random.default_rng(cfg.seed).permutation(len(full))
    legacy = list(expand_specs(specs, center_first=False))
    for level in (1, 7, 20):
        parts, _ = stage_patch(legacy[level][1])
        selected = set(order[:int(np.ceil(level / 20 * len(full)))])
        expected = [b.top[:, :2] for i, b in enumerate(full) if i in selected]
        np.testing.assert_array_equal([b.top[:, :2] for b in parts[3:]], expected)


def test_training_has_obstacles_even_before_full_difficulty():
    for _, cfg in stage_specs("D", "train", [11], 2, box_layout="v2"):
        if cfg.kind != "random_boxes":
            continue
        prev = set()
        for level in range(21):
            parts, spawn = stage_patch(scaled_spec(cfg, level))
            if level == 0:
                assert len(parts) == 1
                continue
            coords = {b.top[:, :2].tobytes() for b in parts[3:]}
            assert prev <= coords
            prev = coords
            hits = crossings(parts, spawn[1])
            assert hits and 1.85 <= hits[0] < 2.6
            assert all(b.top[0, 2] > 0 for b in parts[3:])
        assert len(hits) >= 3


def test_validation_and_fresh_layouts_block_straight_paths():
    for specs in (stage_specs("D", "validation", range(10), box_layout="v2"),
                  layouts(box_layout="v2")):
        for _, cfg in specs:
            if cfg.kind == "random_boxes":
                parts, spawn = stage_patch(cfg)
                assert len(crossings(parts, spawn[1])) >= 3
                for offset in np.linspace(-.6, .6, 25):
                    assert crossings(parts, spawn[1] + offset)
