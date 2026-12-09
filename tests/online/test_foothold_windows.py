"""Check pre-action foot ownership, query budget and exact replay of selected rows."""

import pytest
import torch

from research_a.models.rollout import unpack
from research_a.online.footholds import FootholdPredictor
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.terrain_course import TerrainCourse, course_specs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA PSTM")
def test_foot_queries_and_replay_across_batch_sizes():
    device = "cuda:0"
    atlas = TerrainCourse(course_specs("validation", [1]))
    model = FootholdPredictor()
    weight = model.state_dict()
    sensor = GpuCourseDepth(
        atlas,
        130,
        device,
        replay_capacity=0,
        query_layout="fpm",
        fpm_weights=weight,
        command=lambda s: torch.zeros_like(s[0]),
    )

    class Capture:
        def read(self, refs, xy):
            self.xy = xy.clone()
            return xy[:, :, 0], None

    sensor.surfaces = Capture()
    raw = torch.randn(130, 71, device=device)
    raw[:, 3:7] = raw.new_tensor([1, 0, 0, 0])
    sensor.features(unpack(raw), None)
    full = sensor.surfaces.xy
    indices = torch.arange(129, -1, -3, device=device)
    sensor.features(unpack(raw[indices]), None)
    torch.testing.assert_close(sensor.surfaces.xy, full[indices], rtol=0, atol=0)
    sensor.predictor.net[-1].weight.zero_()
    sensor.predictor.net[-1].bias.copy_(raw.new_tensor([0.2, 0.16, 0.4, -0.18]))
    sensor.features(unpack(raw), None)
    expected = raw[:, :2, None].transpose(1, 2) + sensor.grid
    delta = (sensor.surfaces.xy - expected).reshape(130, 7, 5, 2)
    offsets = raw.new_tensor(
        [[0.4, -0.07], [0.4, -0.07], [0, 0], [0.2, 0.05], [0.2, 0.05]]
    )
    torch.testing.assert_close(delta, offsets.expand_as(delta))


def test_foothold_labels_require_both_strictly_future_contacts_in_episode():
    from research_a.online.footholds import future_footholds

    # Left starts in stance, right in swing. Left's next landing is frame 3,
    # right's is frame 2. Frame 5 ends the episode before either lands again.
    contacts = torch.tensor([
        [True, False], [False, False], [False, True], [True, True],
        [True, False], [False, False], [True, True],
    ])[:, None]
    ended = torch.tensor([False, False, False, False, False, True, False])[:, None]
    feet = torch.arange(42, dtype=torch.float32).reshape(7, 1, 2, 3)
    positions = torch.broadcast_to(torch.tensor([1., 2., 3.]), (7, 1, 3))
    rotation = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    rotations = rotation.expand(7, 1, 3, 3)
    labels, valid = future_footholds(contacts, ended, positions, rotations, feet)
    assert valid[:, 0].tolist() == [True, True, False, False, False, False, False]
    expected = (torch.stack((feet[3, 0, 0], feet[2, 0, 1])) - positions[0, 0]) @ rotation
    torch.testing.assert_close(labels[0, 0], expected[:, :2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA PSTM")
def test_online_foothold_windows_switch_from_fixed_to_root_frame_centers():
    device = "cuda:0"
    atlas = TerrainCourse(course_specs("validation", [1]))
    sensor = GpuCourseDepth(
        atlas, 1, device, replay_capacity=0, query_layout="fpm",
        fpm_online=True, command=lambda s: torch.zeros_like(s[0]),
    )

    class Capture:
        def read(self, refs, xy):
            self.xy = xy.clone()
            return xy[:, :, 0], None

    sensor.surfaces = Capture()
    raw = torch.zeros(1, 71, device=device)
    raw[0, 3:7] = raw.new_tensor([0.8660254, 0, 0.5, 0])
    state = unpack(raw)
    sensor.predictor.net[-1].weight.zero_()
    sensor.predictor.net[-1].bias.copy_(raw.new_tensor([0.4, 0.11, 0.2, -0.11]))
    sensor.features(state, None)
    torch.testing.assert_close(sensor.surfaces.xy[0], sensor.grid)
    sensor.fpm_active.fill_(True)
    sensor.features(state, None)
    delta = (sensor.surfaces.xy[0] - sensor.grid).reshape(7, 5, 2)
    expected = raw.new_tensor([[0.1, 0], [0.1, 0], [0, 0], [0.2, 0], [0.2, 0]])
    torch.testing.assert_close(delta, expected.expand_as(delta))


def test_online_fpm_uses_successor_input_and_ignores_overwritten_labels():
    from research_a.online.footholds import OnlineFootholdTrainer
    from research_a.online.replay import FRAME, OnlineReplay

    replay = OnlineReplay(1, "cpu", capacity=12)
    states = torch.zeros(33, 1, 71)
    states[:, 0, 0] = torch.arange(33, dtype=torch.float32)
    states[:, 0, 3] = 1

    class Geometry:
        def feet(self, state):
            return state[0][:, None] + torch.zeros(2, 3), None

    def append(tick):
        state, successor = states[tick:tick + 2]
        replay.append(
            state=state, next_state=successor, episode=torch.tensor([0]),
            step=torch.tensor([tick]), fallen=torch.tensor([False]),
            timeout=torch.tensor([False]), frame=torch.zeros(1, FRAME),
            command=torch.full((1, 3), float(tick)),
            fpm_contact=torch.tensor([[tick == 1, tick == 2]]),
        )

    for tick in range(5):
        append(tick)
    model = FootholdPredictor(online=True)
    trainer = OnlineFootholdTrainer(model)
    trainer.refresh(replay, Geometry())
    assert trainer.starts.tolist() == [0]
    loss = trainer.update(replay, 2, 1, torch.Generator().manual_seed(0))
    assert loss.isfinite()
    torch.testing.assert_close(model.norm.mean[9:12], torch.ones(3))
    for tick in range(5, 17):
        append(tick)
    assert trainer.update(replay, 2, 1, None) is None
