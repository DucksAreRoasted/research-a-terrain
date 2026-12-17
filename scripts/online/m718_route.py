"""Autonomous full routes; no preview calls and no failure oracle at inference."""

import gc

import numpy as np
import torch
from m7_forks import perturb
from m718_data import ROOT, TEST, rollout

from research_a.online.recovery_student import PulseController, RecoveryStudent


def load():
    package = torch.load(ROOT / "student.pt", weights_only=True, map_location="cpu")
    assert not set(package["seeds"]).intersection(s[2] for s in TEST)
    model = RecoveryStudent()
    model.load_state_dict(package["state"])
    return model.eval().cuda(), package["threshold"]


def table(e):
    return perturb(e, np.repeat([0, 1], 9), np.tile(np.arange(9), 2)).view(2, 9, 29)


if __name__ == "__main__":
    model, margin = load()

    def build(e):
        return PulseController(model, table(e), e.num_envs, margin)

    for source in TEST:
        gc.collect()
        torch.cuda.empty_cache()
        rollout(source, student=build)
