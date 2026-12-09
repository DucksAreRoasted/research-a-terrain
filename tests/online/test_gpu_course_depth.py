"""Compare training depth and causal history against the MuJoCo reference."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.course_depth import CourseDepth
from research_a.online.gpu_course_depth import FixedImaginedDepth, GpuCourseDepth
from research_a.online.terrain_course import TerrainCourse, course_specs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_gpu_depth_matches_reference_over_the_six_terrain_families():
    device = "cuda:0"
    atlas = TerrainCourse(course_specs("validation", [2]))
    gpu = GpuCourseDepth(atlas, 6, device, actor_batch=6)
    reference = CourseDepth(atlas, 6, device)
    ground = atlas.lookup(device)
    raw = torch.zeros(6, 71, device=device)
    raw[:, 3] = 1
    episodes = torch.zeros(6, dtype=torch.long, device=device)
    origin = torch.tensor(atlas.origins, device=device)
    steps = episodes.clone()
    eligible = None
    total = 0
    largest = 0.0
    for tick in range(92):
        raw[:, :3] = origin
        raw[:, 0] += 1.45 + tick * 0.036
        raw[:, 1] += 4 + 0.12 * np.sin(tick / 11)
        raw[:, 2] = 0.78 + ground.query(raw[:, :2])[0]
        yaw = 0.08 * np.sin(tick / 19)
        raw[:, 3] = np.cos(yaw)
        raw[:, 6] = np.sin(yaw)
        if tick == 53:
            episodes[1::2] += 1
            steps[1::2] = 0
        actual = gpu.observe(raw, steps, episodes, tick)
        expected = reference.observe(raw, steps, episodes, tick)
        torch.testing.assert_close(actual[:, 35:], expected[:, 35:], rtol=0, atol=0)
        total += actual[:, 35:].numel()
        largest = max(largest, (actual[:, :35] - expected[:, :35]).abs().max().item())
        if tick == 49:
            eligible = (raw.clone(), steps.clone(), episodes.clone(), actual.clone())
        steps += 1
    print(
        f"tested {total} sequential validity flags, max normalized height error {largest:.8f}"
    )
    assert largest <= 0.002  # 0.2 mm in height before feature scaling.
    past, then_steps, then_episodes, observed = eligible
    rows = torch.arange(6, device=device)
    ticks = torch.full_like(rows, 49)
    replay = SimpleNamespace(
        capacity=1,
        data=dict(
            episode=then_episodes[None],
            step=then_steps[None],
            terrain_observation=observed[None],
        ),
    )
    branch = gpu.branch(replay, dict(start=ticks, env=rows))
    torch.testing.assert_close(branch(unpack(past)), observed, atol=0, rtol=0)
    assert gpu.paired_starts == 6
    different = steps.new_tensor([0, 1, 2, 3, 4, 0])
    fork = gpu.branch(replay, dict(start=ticks, env=rows))
    fork.steps = different
    fixed = FixedImaginedDepth(
        gpu, fork.refs.clone(), fork.stamps.clone(), fork.start, different, fork.scratch
    )
    for offset in range(9):
        moved = past.clone()
        moved[:, 0] += offset * 0.013
        state = unpack(moved)
        torch.testing.assert_close(fork(state), fixed(state), rtol=0, atol=0)
    assert gpu.imagined_exposures > 0
    assert int(fixed.exposures) == 9
    rendered = wp.to_torch(gpu.surfaces.frames.depth)
    assert rendered.is_cuda


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_past_exposure_can_be_rebuilt_after_its_slot_wraps():
    device = "cuda:0"
    atlas = TerrainCourse([next(course_specs("validation", [0]))])
    gpu = GpuCourseDepth(atlas, 1, device, actor_batch=1)
    raw = torch.zeros(1, 71, device=device)
    raw[:, :4] = raw.new_tensor([1.5, 4.0, 0.78, 1.0])
    step = torch.zeros(1, dtype=torch.long, device=device)
    old = gpu.observe(raw, step, step, 0)
    for tick in range(1, gpu.capacity + 2):
        gpu.observe(raw, step, step + tick, tick)
    replay = SimpleNamespace(
        capacity=1,
        data=dict(episode=step[None], step=step[None], terrain_observation=old[None]),
    )
    past = gpu.branch(replay, dict(start=step, env=step))
    torch.testing.assert_close(past(unpack(raw)), old, rtol=0, atol=0)
    assert gpu.rebuilt_exposures == 1
