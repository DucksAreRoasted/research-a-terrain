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
