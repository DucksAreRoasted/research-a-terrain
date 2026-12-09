"""Imagination uses causal physical history and its own subsequent exposures."""

from types import SimpleNamespace

import numpy as np
import torch

from research_a.online.course_depth import DEPTH_AGE, ImaginedDepth, causal_frames


def test_causal_frames_ignore_future_and_previous_episodes():
    now = 100
    history = [
        (3, SimpleNamespace(tick=now - DEPTH_AGE - 1)),
        (3, SimpleNamespace(tick=now - DEPTH_AGE)),
        (2, SimpleNamespace(tick=now - 1)),
        (3, SimpleNamespace(tick=now)),
        (3, SimpleNamespace(tick=now + 1)),
    ]
    assert [frame.tick for frame in causal_frames(history, 3, now)] == [
        now - DEPTH_AGE,
        now,
    ]


def test_imagined_exposure_uses_predicted_pose_and_does_not_mutate_prefix():
    class Sensor:
        imagined_exposures = 0
        paired_starts = 0

        def poses(self, state):
            return state

        def expose(self, position, rotation, tick):
            return SimpleNamespace(tick=tick, x=position[0])

        def read(self, positions, rotations, histories, ticks):
            return torch.tensor(
                [[history[-1].x] for history in histories], dtype=torch.float32
            )

    sensor = Sensor()
    prefix = [SimpleNamespace(tick=200, x=1.0)]
    branch = ImaginedDepth(sensor, [prefix], [200], [4], torch.tensor([[1.0]]))
    rotation = np.eye(3)[None]
    torch.testing.assert_close(
        branch((np.array([[1.0, 0, 1]]), rotation)), torch.tensor([[1.0]])
    )
    torch.testing.assert_close(
        branch((np.array([[1.4, 0, 1]]), rotation)), torch.tensor([[1.4]])
    )
    assert sensor.paired_starts == 1
    assert sensor.imagined_exposures == 1
    assert [frame.tick for frame in prefix] == [200]
