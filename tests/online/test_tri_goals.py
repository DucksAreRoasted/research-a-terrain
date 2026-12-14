from types import SimpleNamespace

import pytest
import torch

from research_a.models.rollout import expmap
from research_a.online import gpu_course_depth as depth
from research_a.online.tri_goals import (
    SwingGoal,
    pitch_residual,
    robust_choice,
    touchdown,
)


def test_world_goal_survives_translation_and_tilt_without_creating_predictor(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("goal path used FPM")

    class Surface:
        def __init__(self, *args):
            pass

        def read(self, refs, xy):
            return xy[..., 0] * 0, None

    monkeypatch.setattr(depth, "FootholdPredictor", forbidden)
    monkeypatch.setattr(depth, "GpuDepthSurfaces", Surface)
    pos = torch.zeros(2, 3)
    r = torch.eye(3).expand(2, -1, -1)
    foot = torch.tensor([0, 1])
    goal = SwingGoal((pos, r), foot, torch.tensor([0.11, 0.21]))
    sensor = depth.GpuCourseDepth(None, 2, "cpu", query_layout="tgi", goal_policy=goal)
    pos = pos + 0.04
    r = expmap(torch.tensor([[0.1, 0.2, -0.1], [-0.1, 0.2, 0.1]]))
    scan, _ = sensor.features((pos, r, torch.zeros(2, 29)), None, torch.zeros(2, 3))
    xy = scan.view(2, 2, 51)[torch.arange(2), foot, :2]
    torch.testing.assert_close(
        pos[:, :2] + (r[:, :2, :2] @ xy[..., None]).squeeze(-1), goal.world
    )
    with pytest.raises(ValueError):
        depth.GpuCourseDepth(
            None, 2, "cpu", query_layout="tgi", goal_policy=goal, fpm_online=True
        )


def test_pitch_only_moves_selected_leg_and_releases():
    joints = SimpleNamespace(
        names=[
            f"{side}_{joint}_pitch_joint"
            for side in ("left", "right")
            for joint in ("hip", "ankle")
        ]
    )
    out = pitch_residual(joints, torch.tensor([1, 0]), torch.tensor([0.05, -0.05]), 32)
    assert out[0, 0, 2] < 0 and out[0, 1, 0] > 0
    assert not out[:, 0, :2].any() and not out[:, 1, 2:].any()
    assert not out[12:].any()
    torch.testing.assert_close(out.sum(-1), torch.zeros(32, 2))


def test_touchdown_requires_air_and_sustained_load_before_failure():
    loads = torch.tensor(
        [[50, 0, 0], [50, 0, 0], [50, 50, 50], [50, 0, 50], [50, 50, 50], [50, 50, 50]]
    )
    failed = torch.zeros_like(loads, dtype=torch.bool)
    failed[3, 2] = True
    first, valid = touchdown(loads, failed)
    assert valid.tolist() == [False, True, False]
    assert first[1] == 4


def test_uncertain_winner_can_lose_to_robust_center():
    values = torch.tensor([[[1.0], [3.0]], [[1.0], [0.0]], [[1.0], [1.0]]])
    assert robust_choice(values, 0).item() == 1
    assert robust_choice(values).item() == 0


def test_support_choice_abstains_on_unknown_or_flat_and_avoids_edge():
    from research_a.online.tri_goals import support_choice

    heights = torch.zeros(3, 3, 3, 9)
    heights[0] = torch.nan
    heights[2, :2, :, :4] = 0.2
    assert support_choice(heights).tolist() == [0, 0, 2]


def test_toe_off_correction_never_changes_window_and_stops_on_load():
    from research_a.online.tri_goals import ReactiveGoals

    goals = ReactiveGoals(1, "cpu")
    goals.advance(torch.tensor([[45.0, 45.0]]))
    goals.advance(torch.tensor([[0.0, 45.0]]))

    class Surface:
        def read(self, refs, xy):
            assert xy.shape == (1, 162, 2)
            heights = xy.new_zeros(1, 2, 3, 3, 9)
            heights[:, :, :2, :, :4] = 0.2
            return heights.flatten(1), None

    x = goals(
        (torch.zeros(1, 3), torch.eye(3)[None]),
        torch.tensor([[0.45, 0.0, 0.0]]),
        Surface(),
        None,
    )
    torch.testing.assert_close(x[0, 0, 0], torch.tensor(0.49 * 0.45))
    torch.testing.assert_close(goals.shift, torch.tensor([[0.05, 0.0]]))
    goals.advance(torch.tensor([[45.0, 45.0]]))
    assert not goals.shift.any()
